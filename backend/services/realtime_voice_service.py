"""Real-time streaming WebSocket voice pipeline (STT -> Context -> LLM -> SentenceBuffer -> TTS)."""

from __future__ import annotations

import asyncio
import logging
import queue
import threading
import time
from typing import Any
from uuid import UUID

import httpx
import numpy as np
from sqlalchemy.orm import sessionmaker

from backend.services.audio_buffer import float32_to_pcm16_le
from backend.services.context_manager import ContextOverflowError
from backend.services.conversation_service import (
    _load_chronological_history,
    _persist_turn_atomic,
)
from backend.services.llm_service import (
    AgentSnapshot,
    InactiveAgentError,
    UnsupportedAgentConfigError,
)
from backend.services.model_manager import (
    ModelInitializationError,
    ModelManager,
    ModelUnavailableError,
)
from backend.services.rag_service import prepare_rag_turn_sync
from backend.services.session_service import (
    InvalidSessionStateError,
    SessionLockManager,
    SessionNotFoundError,
    SessionServiceError,
    get_session_by_id,
)
from backend.services.stt_service import (
    UnsupportedLanguageError,
    call_stt_transcribe,
    normalize_stt_language,
)
from backend.services.voice_service import (
    EmptyTranscriptionError,
    validate_agent_voice_pipeline_config,
)
from backend.services.websocket_manager import WebSocketConnection
from engine.text_buffer import SentenceBuffer
from engine.voice_normalization import normalize_text_for_speech

logger = logging.getLogger("voice_ai_platform.realtime_voice")


def _load_turn_context_sync(
    db_bind: Any,
    session_id: UUID,
    settings,
) -> tuple[AgentSnapshot, list[dict[str, str]]]:
    """Load session snapshot and chronological history in a short read transaction."""
    from backend.services.conversation_service import _extract_session_snapshot

    session_factory = sessionmaker(
        bind=db_bind,
        autocommit=False,
        autoflush=False,
        expire_on_commit=False,
    )
    db = session_factory()
    try:
        session_obj = get_session_by_id(db, session_id)
        if session_obj.status != "active":
            raise InvalidSessionStateError(
                f"Session is '{session_obj.status}' and cannot accept new turns."
            )
        snapshot = _extract_session_snapshot(session_obj, settings)
        validate_agent_voice_pipeline_config(snapshot, settings)
        history = _load_chronological_history(db, session_id)
        db.rollback()
        return snapshot, history
    finally:
        db.close()


async def execute_realtime_voice_turn(
    *,
    conn: WebSocketConnection,
    session_id: UUID,
    turn_id: str,
    utterance_audio: np.ndarray,
    audio_buffer_seconds: float,
    endpoint_detection_delay_ms: float,
    db_bind: Any,
    model_manager: ModelManager,
    lock_manager: SessionLockManager,
    cancel_event: threading.Event,
    owner_id: UUID | None = None,
) -> bool:
    """Run one complete real-time half-duplex turn over WebSocket.

    Returns:
        True if audio was generated and streamed (caller should wait for playback_done),
        False if the turn ended early via error/empty transcription (resume listening).
    """
    if not lock_manager.acquire(session_id):
        await conn.send_error(
            code="session_busy",
            detail="Another turn is already in progress for this session.",
            turn_id=turn_id,
            recoverable=True,
        )
        return False

    if not model_manager.try_acquire_inference_slot():
        lock_manager.release(session_id)
        await conn.send_error(
            code="capacity_exceeded",
            detail="Inference service is at capacity. Please retry shortly.",
            turn_id=turn_id,
            recoverable=True,
        )
        return False

    loop = asyncio.get_running_loop()
    out_queue: asyncio.Queue[tuple[str, Any] | None] = asyncio.Queue(
        maxsize=max(4, model_manager.settings.WS_OUTGOING_AUDIO_QUEUE_SIZE)
    )
    turn_start = time.perf_counter()

    def _put_backpressured(item: tuple[str, Any] | None) -> None:
        while not cancel_event.is_set() and not conn.closed:
            fut = asyncio.run_coroutine_threadsafe(out_queue.put(item), loop)
            try:
                fut.result(timeout=0.5)
                return
            except TimeoutError:
                continue
            except Exception:
                return

    def _pipeline_worker() -> None:
        stream_gen = None
        tts_thread: threading.Thread | None = None
        sentinel = object()
        text_queue: queue.Queue[str | object] = queue.Queue(maxsize=8)
        tts_errors: list[Exception] = []
        tts_metrics_acc: dict[str, Any] = {
            "first_audio_at": None,
            "first_text_queued_at": None,
            "tts_load_seconds": 0.0,
            "tts_queue_wait_seconds": None,
            "tts_first_chunk_seconds": None,
            "tts_total_seconds": 0.0,
            "output_audio_seconds": 0.0,
        }

        try:
            # 1. Load session snapshot + history in a short read transaction
            snapshot, history = _load_turn_context_sync(
                db_bind,
                session_id,
                model_manager.settings,
            )
            stt_language = normalize_stt_language(snapshot.language)

            if cancel_event.is_set():
                return

            # 2. STT (Faster Whisper) - separate model load, preprocess, and inference
            _put_backpressured(("transcribing", {}))
            t_stt_load0 = time.perf_counter()
            already_stt_ready = (
                getattr(model_manager, "_stt_state", "ready") == "ready"
                and getattr(model_manager, "_stt_model_id", None) in (None, snapshot.stt_model)
            )
            stt = model_manager.get_stt(model_size=snapshot.stt_model)
            stt_load_seconds = (
                0.0 if already_stt_ready else round(time.perf_counter() - t_stt_load0, 4)
            )
            with model_manager.stt_infer_lock:
                stt_result = call_stt_transcribe(
                    stt,
                    utterance_audio,
                    language=stt_language,
                    sample_rate=model_manager.settings.AUDIO_SAMPLE_RATE,
                    beam_size=snapshot.stt_beam_size,
                    vocabulary_hints=snapshot.vocabulary_hints,
                )

            user_text = stt_result.get("text", "").strip()
            if not user_text:
                raise EmptyTranscriptionError(
                    "No usable speech was detected in that utterance."
                )

            stt_preprocess_seconds = float(
                stt_result.get("preprocess_time_seconds", 0.0)
            )
            stt_infer_seconds = float(
                stt_result.get("infer_time_seconds", stt_result["processing_time_seconds"])
            )

            _put_backpressured(
                (
                    "transcript",
                    {
                        "text": user_text,
                        "language": stt_result.get("language", stt_language),
                        "stt_latency_seconds": stt_result["processing_time_seconds"],
                        "stt_load_seconds": stt_load_seconds,
                        "stt_preprocess_seconds": stt_preprocess_seconds,
                        "stt_infer_seconds": stt_infer_seconds,
                        "audio_duration_seconds": stt_result["audio_duration_seconds"],
                    },
                )
            )

            if cancel_event.is_set():
                return

            # 3 & 4. Unified RAG + Tools + LLM -> SentenceBuffer -> Kokoro TTS
            from backend.schemas.rag import RAGTelemetry
            from backend.schemas.tool_execution import ToolTurnTelemetry

            effective_owner = owner_id if owner_id is not None else snapshot.owner_id
            prepared = None
            rag_telemetry = RAGTelemetry(rag_enabled=bool(snapshot.rag_enabled))
            rag_sources: list[Any] = []
            sources_payload: list[dict[str, Any]] = []
            rag_payload = rag_telemetry.model_dump(mode="json")
            built_context = None
            context_build_seconds = 0.0
            rag_stage_wall_seconds = 0.0
            tool_telemetry = ToolTurnTelemetry(
                tools_enabled=bool(snapshot.tools_enabled),
                policy=snapshot.tool_execution_policy,
            )
            tool_executions_payload: list[dict[str, Any]] = []
            pending_confirmations_payload: list[dict[str, Any]] = []

            if snapshot.rag_enabled:
                _put_backpressured(
                    (
                        "retrieval_started",
                        {
                            "rag_enabled": True,
                            "policy": snapshot.knowledge_response_policy,
                        },
                    )
                )

            if not snapshot.tools_enabled:
                t_rag0 = time.perf_counter()
                prepared = prepare_rag_turn_sync(
                    db_bind=db_bind,
                    owner_id=effective_owner,
                    agent=snapshot,
                    current_user_message=user_text,
                    history_messages=history,
                    model_manager=model_manager,
                    settings=model_manager.settings,
                )
                rag_stage_wall_seconds = round(time.perf_counter() - t_rag0, 4)
                rag_telemetry = prepared.telemetry
                rag_sources = list(prepared.sources)
                sources_payload = [s.model_dump(mode="json") for s in prepared.sources]
                rag_payload = rag_telemetry.model_dump(mode="json")
                built_context = prepared.built_context
                context_build_seconds = rag_telemetry.context_build_latency_seconds

                if snapshot.rag_enabled:
                    _put_backpressured(("retrieval_completed", rag_payload))
                    _put_backpressured(
                        (
                            "knowledge_sources",
                            {
                                "sources": sources_payload,
                                "rag": rag_payload,
                            },
                        )
                    )

                if cancel_event.is_set():
                    return

            _put_backpressured(("thinking", {}))

            def _emit_audio_chunk(
                pcm_audio: np.ndarray,
                synth_metrics: dict[str, Any],
                sample_rate: int,
                synth_started_at: float,
            ) -> None:
                pcm16_bytes = float32_to_pcm16_le(pcm_audio)
                if not pcm16_bytes or cancel_event.is_set() or conn.closed:
                    return

                is_first = tts_metrics_acc["first_audio_at"] is None
                if is_first:
                    now = time.perf_counter()
                    tts_metrics_acc["first_audio_at"] = now
                    tts_metrics_acc["tts_first_chunk_seconds"] = round(
                        float(
                            synth_metrics.get(
                                "first_audio_latency_seconds",
                                now - synth_started_at,
                            )
                        ),
                        4,
                    )

                tts_metrics_acc["tts_total_seconds"] += float(
                    synth_metrics["processing_time_seconds"]
                )
                tts_metrics_acc["output_audio_seconds"] += float(
                    synth_metrics["audio_duration_seconds"]
                )
                _put_backpressured(
                    (
                        "audio",
                        {
                            "bytes": pcm16_bytes,
                            "sample_rate": sample_rate,
                            "time_to_first_audio_seconds": (
                                round(tts_metrics_acc["first_audio_at"] - turn_start, 4)
                                if is_first and tts_metrics_acc["first_audio_at"] is not None
                                else None
                            ),
                            "tts_first_chunk_seconds": (
                                tts_metrics_acc["tts_first_chunk_seconds"]
                                if is_first
                                else None
                            ),
                        },
                    )
                )

            def _tts_worker() -> None:
                try:
                    t_tts_load0 = time.perf_counter()
                    already_tts_ready = (
                        getattr(model_manager, "_tts_state", "ready") == "ready"
                        and getattr(model_manager, "_tts_runtime", None) in (None, snapshot.tts_runtime)
                    )
                    tts = model_manager.get_tts(runtime=snapshot.tts_runtime)
                    if not already_tts_ready:
                        tts_metrics_acc["tts_load_seconds"] = round(
                            time.perf_counter() - t_tts_load0, 4
                        )
                    while not cancel_event.is_set() and not conn.closed:
                        try:
                            item = text_queue.get(timeout=0.05)
                        except queue.Empty:
                            continue
                        if item is sentinel:
                            break

                        sentence_text, queued_at = item  # type: ignore[misc]
                        with model_manager.tts_infer_lock:
                            model_manager._configure_torch_threads()
                            synth_started_at = time.perf_counter()
                            if tts_metrics_acc["tts_queue_wait_seconds"] is None:
                                tts_metrics_acc["tts_queue_wait_seconds"] = round(
                                    max(0.0, synth_started_at - queued_at), 4
                                )
                            if hasattr(tts, "stream_pcm"):
                                for pcm_chunk, synth_metrics in tts.stream_pcm(
                                    str(sentence_text),
                                    voice=snapshot.voice,
                                    speed=1.0,
                                ):
                                    if cancel_event.is_set() or conn.closed:
                                        break
                                    _emit_audio_chunk(
                                        pcm_chunk,
                                        synth_metrics,
                                        tts.sample_rate,
                                        synth_started_at,
                                    )
                            else:
                                pcm_audio, synth_metrics = tts.synthesize_pcm(
                                    str(sentence_text),
                                    voice=snapshot.voice,
                                    speed=1.0,
                                )
                                _emit_audio_chunk(
                                    pcm_audio,
                                    synth_metrics,
                                    tts.sample_rate,
                                    synth_started_at,
                                )
                except Exception as exc:
                    tts_errors.append(exc)

            tts_thread = threading.Thread(
                target=_tts_worker,
                name=f"ws-tts-{turn_id}",
                daemon=True,
            )
            tts_thread.start()

            sentence_buffer = SentenceBuffer(
                min_chars=6,
                max_chars=110,
                first_clause_min_chars=12,
                first_chunk_max_chars=60,
            )
            llm = model_manager.get_llm()
            llm_metrics: dict[str, Any] = {}
            full_answer = ""
            llm_stage_start = time.perf_counter()
            first_synth_token_at: float | None = None
            sentence_buffer_delay_seconds: float | None = None

            def _nn(val: Any) -> float | None:
                if val is None or not isinstance(val, (int, float)):
                    return None
                return round(max(0.0, float(val)), 4)

            def _push_tts_segment(segment_text: str) -> None:
                nonlocal sentence_buffer_delay_seconds
                spoken_text = normalize_text_for_speech(
                    segment_text,
                    language=snapshot.language,
                )
                if not spoken_text:
                    return
                queued_at = time.perf_counter()
                if tts_metrics_acc["first_text_queued_at"] is None:
                    tts_metrics_acc["first_text_queued_at"] = queued_at
                    ref_start = first_synth_token_at if first_synth_token_at is not None else llm_stage_start
                    sentence_buffer_delay_seconds = round(
                        max(0.0, queued_at - ref_start), 4
                    )
                while not cancel_event.is_set() and not conn.closed and not tts_errors:
                    try:
                        text_queue.put((spoken_text, queued_at), timeout=0.05)
                        break
                    except queue.Full:
                        continue

            if snapshot.tools_enabled:
                from backend.services.agent_orchestrator import orchestrate_agent_turn_sync

                t_orch0 = time.perf_counter()

                def _on_rag_events(tel, srcs) -> None:
                    nonlocal rag_telemetry, rag_sources, sources_payload, rag_payload
                    nonlocal context_build_seconds, rag_stage_wall_seconds
                    rag_telemetry = tel
                    rag_sources = list(srcs)
                    sources_payload = [s.model_dump(mode="json") for s in srcs]
                    rag_payload = tel.model_dump(mode="json")
                    context_build_seconds = tel.context_build_latency_seconds
                    rag_stage_wall_seconds = round(time.perf_counter() - t_orch0, 4)
                    _put_backpressured(("retrieval_completed", rag_payload))
                    _put_backpressured(
                        (
                            "knowledge_sources",
                            {"sources": sources_payload, "rag": rag_payload},
                        )
                    )

                def _on_text_token(tok: str) -> None:
                    nonlocal first_synth_token_at
                    if cancel_event.is_set() or conn.closed or tts_errors:
                        return
                    if first_synth_token_at is None:
                        first_synth_token_at = time.perf_counter()
                    _put_backpressured(("delta", {"text": tok}))
                    for sentence in sentence_buffer.add(tok):
                        _push_tts_segment(sentence)

                outcome = orchestrate_agent_turn_sync(
                    db_bind=db_bind,
                    owner_id=effective_owner,
                    agent=snapshot,
                    session_id=session_id,
                    turn_id=turn_id,
                    current_user_message=user_text,
                    history_messages=history,
                    model_manager=model_manager,
                    settings=model_manager.settings,
                    on_rag_events=_on_rag_events,
                    on_tool_event=lambda ev_name, payload: _put_backpressured(
                        (f"tool_event:{ev_name}", payload)
                    ),
                    on_text_token=_on_text_token,
                    is_cancelled=lambda: cancel_event.is_set()
                    or conn.closed
                    or bool(tts_errors),
                )
                full_answer = outcome.response_text.strip()
                llm_metrics = outcome.llm_metrics
                rag_telemetry = outcome.rag_telemetry
                rag_sources = list(outcome.sources)
                sources_payload = [s.model_dump(mode="json") for s in outcome.sources]
                rag_payload = rag_telemetry.model_dump(mode="json")
                context_build_seconds = rag_telemetry.context_build_latency_seconds
                tool_telemetry = outcome.tool_telemetry
                tool_executions_payload = [
                    t.model_dump(mode="json") for t in outcome.tool_executions
                ]
                pending_confirmations_payload = [
                    p.model_dump(mode="json") for p in outcome.pending_confirmations
                ]
            elif prepared is not None and prepared.fallback_direct_response is not None:
                first_synth_token_at = time.perf_counter()
                full_answer = prepared.fallback_direct_response
                llm_metrics = {"ttft_seconds": 0.0, "total_latency_seconds": 0.0}
                _put_backpressured(("delta", {"text": full_answer}))
                for sentence in sentence_buffer.add(full_answer):
                    _push_tts_segment(sentence)
            else:
                assert built_context is not None
                try:
                    stream_gen = llm.stream_stateless(
                        messages=built_context.messages,
                        model=snapshot.llm_model,
                        temperature=snapshot.temperature,
                        max_tokens=snapshot.max_tokens,
                        context_size=model_manager.settings.LLM_CONTEXT_SIZE,
                        timeout=model_manager.settings.LLM_REQUEST_TIMEOUT_SECONDS,
                    )

                    for event in stream_gen:
                        if cancel_event.is_set() or conn.closed or tts_errors:
                            break

                        etype = event.get("type")
                        if etype == "token":
                            if first_synth_token_at is None:
                                first_synth_token_at = time.perf_counter()
                            tok = event["content"]
                            _put_backpressured(("delta", {"text": tok}))
                            for sentence in sentence_buffer.add(tok):
                                _push_tts_segment(sentence)
                        elif etype == "done":
                            full_answer = event.get("content", "").strip()
                            llm_metrics = event.get("metrics", {})
                            break
                except httpx.TimeoutException as exc:
                    raise TimeoutError("LLM inference timed out.") from exc
                except (httpx.HTTPError, RuntimeError, ValueError) as exc:
                    logger.warning("Realtime LLM failure for session=%s: %s", session_id, type(exc).__name__)
                    raise ModelUnavailableError("Local LLM service is unavailable.") from exc
                finally:
                    if stream_gen is not None:
                        try:
                            stream_gen.close()
                        except Exception:
                            pass

            if not cancel_event.is_set() and not conn.closed and not tts_errors:
                for tail in sentence_buffer.flush():
                    _push_tts_segment(tail)

            _put_backpressured(
                (
                    "llm_done",
                    {
                        "llm_ttft_seconds": llm_metrics.get("ttft_seconds", 0.0),
                        "llm_total_latency_seconds": llm_metrics.get(
                            "total_latency_seconds", 0.0
                        ),
                        "sentence_buffer_delay_seconds": sentence_buffer_delay_seconds,
                    },
                )
            )

            # Signal TTS worker to finish queued sentences
            while True:
                try:
                    text_queue.put(sentinel, timeout=0.1)
                    break
                except queue.Full:
                    if cancel_event.is_set() or conn.closed:
                        break

            if tts_thread is not None:
                tts_thread.join()

            if tts_errors:
                raise tts_errors[0]

            if cancel_event.is_set() or conn.closed:
                return

            if not full_answer:
                raise ModelUnavailableError("Local LLM returned an empty response.")

            # Persist completed turn atomically ONLY after full uncancelled generation
            _persist_turn_atomic(
                db_bind,
                session_id,
                user_text,
                full_answer,
                sources=rag_sources,
            )

            first_audio_at = tts_metrics_acc["first_audio_at"]
            time_to_first_audio = (
                round(max(0.0, first_audio_at - turn_start), 4)
                if first_audio_at is not None
                else None
            )

            _put_backpressured(
                (
                    "complete",
                    {
                        "response": full_answer,
                        "sources": sources_payload,
                        "rag": rag_payload,
                        "tool_executions": tool_executions_payload,
                        "pending_confirmations": pending_confirmations_payload,
                        "tools": tool_telemetry.model_dump(mode="json"),
                        "metrics": {
                            "audio_buffer_seconds": _nn(audio_buffer_seconds) or 0.0,
                            "endpoint_detection_delay_ms": round(
                                max(0.0, float(endpoint_detection_delay_ms)), 2
                            ),
                            "stt_load_seconds": _nn(stt_load_seconds),
                            "stt_preprocess_seconds": _nn(stt_preprocess_seconds),
                            "stt_infer_seconds": _nn(stt_infer_seconds),
                            "stt_latency_seconds": _nn(stt_result.get("processing_time_seconds")),
                            "query_embedding_latency_seconds": _nn(rag_telemetry.query_embedding_latency_seconds),
                            "vector_search_latency_seconds": _nn(rag_telemetry.vector_search_latency_seconds),
                            "retrieval_filtering_latency_seconds": _nn(rag_telemetry.retrieval_filtering_latency_seconds),
                            "context_build_seconds": _nn(context_build_seconds),
                            "total_retrieval_latency_seconds": _nn(rag_telemetry.total_retrieval_latency_seconds),
                            "rag_stage_wall_seconds": _nn(rag_stage_wall_seconds),
                            "candidate_chunk_count": rag_telemetry.candidate_chunk_count,
                            "selected_chunk_count": rag_telemetry.selected_chunk_count,
                            "retrieved_context_tokens": rag_telemetry.retrieved_context_tokens,
                            "rag_grounded": rag_telemetry.grounded,
                            "rag_status": rag_telemetry.status,
                            "rag_policy": rag_telemetry.policy,
                            "tools_enabled": tool_telemetry.tools_enabled,
                            "tool_execution_policy": tool_telemetry.policy,
                            "tool_decision_latency_seconds": _nn(tool_telemetry.tool_decision_latency_seconds),
                            "tool_validation_latency_seconds": _nn(tool_telemetry.tool_validation_latency_seconds),
                            "tool_auth_check_latency_seconds": _nn(tool_telemetry.tool_auth_check_latency_seconds),
                            "tool_execution_latency_seconds": _nn(tool_telemetry.tool_execution_latency_seconds),
                            "tool_result_processing_latency_seconds": _nn(tool_telemetry.tool_result_processing_latency_seconds),
                            "additional_llm_latency_seconds": _nn(tool_telemetry.additional_llm_latency_seconds),
                            "agent_orchestration_latency_seconds": _nn(tool_telemetry.agent_orchestration_latency_seconds),
                            "tool_calls_attempted": tool_telemetry.calls_attempted,
                            "tool_calls_succeeded": tool_telemetry.calls_succeeded,
                            "tool_calls_failed": tool_telemetry.calls_failed,
                            "tool_confirmations_pending": tool_telemetry.confirmations_pending,
                            "llm_ttft_seconds": _nn(llm_metrics.get("ttft_seconds")),
                            "llm_total_latency_seconds": _nn(
                                llm_metrics.get("total_latency_seconds")
                            ),
                            "sentence_buffer_delay_seconds": _nn(sentence_buffer_delay_seconds),
                            "tts_load_seconds": _nn(tts_metrics_acc["tts_load_seconds"]),
                            "tts_queue_wait_seconds": _nn(tts_metrics_acc["tts_queue_wait_seconds"]),
                            "tts_first_chunk_seconds": _nn(tts_metrics_acc["tts_first_chunk_seconds"]),
                            "time_to_first_audio_seconds": time_to_first_audio,
                            "tts_total_latency_seconds": _nn(
                                tts_metrics_acc["tts_total_seconds"]
                            ),
                            "output_audio_duration_seconds": _nn(
                                tts_metrics_acc["output_audio_seconds"]
                            ),
                            "turn_total_seconds": _nn(
                                time.perf_counter() - turn_start
                            ),
                        },
                    },
                )
            )
        except EmptyTranscriptionError as exc:
            _put_backpressured(
                ("error", {"code": "empty_transcription", "detail": str(exc), "recoverable": True})
            )
        except (
            SessionNotFoundError,
            InvalidSessionStateError,
            InactiveAgentError,
            UnsupportedAgentConfigError,
            UnsupportedLanguageError,
            ContextOverflowError,
        ) as exc:
            _put_backpressured(
                ("error", {"code": "invalid_session_or_config", "detail": str(exc), "recoverable": False})
            )
        except (ModelInitializationError, ModelUnavailableError) as exc:
            _put_backpressured(
                ("error", {"code": "model_unavailable", "detail": str(exc), "recoverable": True})
            )
        except TimeoutError:
            _put_backpressured(
                ("error", {"code": "inference_timeout", "detail": "Real-time inference timed out.", "recoverable": True})
            )
        except SessionServiceError:
            _put_backpressured(
                ("error", {"code": "database_error", "detail": "Database failure persisting turn.", "recoverable": True})
            )
        except Exception:
            logger.exception("Unexpected failure in real-time voice worker.")
            _put_backpressured(
                ("error", {"code": "internal_error", "detail": "Unexpected error during voice turn.", "recoverable": True})
            )
        finally:
            if tts_thread is not None and tts_thread.is_alive():
                try:
                    text_queue.put_nowait(sentinel)
                except queue.Full:
                    pass
                tts_thread.join(timeout=2.0)
            model_manager.release_inference_slot()
            lock_manager.release(session_id)
            # Signal async sender loop that worker has completed without QueueFull deadlock
            if not cancel_event.is_set() and not conn.closed:
                try:
                    asyncio.run_coroutine_threadsafe(out_queue.put(None), loop).result(
                        timeout=2.0
                    )
                except Exception:
                    pass
            else:
                def _force_end() -> None:
                    if out_queue.full():
                        try:
                            out_queue.get_nowait()
                        except asyncio.QueueEmpty:
                            pass
                    try:
                        out_queue.put_nowait(None)
                    except asyncio.QueueFull:
                        pass

                try:
                    loop.call_soon_threadsafe(_force_end)
                except RuntimeError:
                    pass

    worker_future = model_manager.submit_inference(_pipeline_worker)

    audio_started = False
    chunk_count = 0
    output_sample_rate = model_manager.settings.TTS_SAMPLE_RATE
    first_audio_sent_at: float | None = None
    had_error = False
    completed_payload: dict[str, Any] | None = None

    try:
        while True:
            item = await out_queue.get()
            if item is None:
                break

            kind, payload = item
            if kind == "transcribing":
                await conn.send_json(
                    {
                        "type": "transcribing",
                        "session_id": str(session_id),
                        "turn_id": turn_id,
                        "state": "transcribing",
                    }
                )
            elif kind == "transcript":
                await conn.send_json(
                    {
                        "type": "transcript",
                        "session_id": str(session_id),
                        "turn_id": turn_id,
                        **payload,
                    }
                )
            elif kind == "retrieval_started":
                await conn.send_json(
                    {
                        "type": "retrieval_started",
                        "session_id": str(session_id),
                        "turn_id": turn_id,
                        **payload,
                    }
                )
            elif kind == "retrieval_completed":
                await conn.send_json(
                    {
                        "type": "retrieval_completed",
                        "session_id": str(session_id),
                        "turn_id": turn_id,
                        **payload,
                    }
                )
            elif kind == "knowledge_sources":
                await conn.send_json(
                    {
                        "type": "knowledge_sources",
                        "session_id": str(session_id),
                        "turn_id": turn_id,
                        **payload,
                    }
                )
            elif kind.startswith("tool_event:"):
                ev_name = kind.split(":", 1)[1]
                await conn.send_json(
                    {
                        "type": ev_name,
                        "session_id": str(session_id),
                        "turn_id": turn_id,
                        **payload,
                    }
                )
            elif kind == "thinking":
                await conn.send_json(
                    {
                        "type": "thinking",
                        "session_id": str(session_id),
                        "turn_id": turn_id,
                        "state": "thinking",
                    }
                )
            elif kind == "delta":
                await conn.send_json(
                    {
                        "type": "assistant_text_delta",
                        "session_id": str(session_id),
                        "turn_id": turn_id,
                        "text": payload["text"],
                    }
                )
            elif kind == "llm_done":
                await conn.send_json(
                    {
                        "type": "llm_done",
                        "session_id": str(session_id),
                        "turn_id": turn_id,
                        **payload,
                    }
                )
            elif kind == "audio":
                if not audio_started:
                    audio_started = True
                    output_sample_rate = payload["sample_rate"]
                    start_msg: dict[str, Any] = {
                        "type": "audio_start",
                        "session_id": str(session_id),
                        "turn_id": turn_id,
                        "state": "speaking",
                        "sample_rate": output_sample_rate,
                        "channels": 1,
                        "encoding": "pcm_s16le",
                    }
                    if payload.get("time_to_first_audio_seconds") is not None:
                        start_msg["time_to_first_audio_seconds"] = payload[
                            "time_to_first_audio_seconds"
                        ]
                    if payload.get("tts_first_chunk_seconds") is not None:
                        start_msg["tts_first_chunk_seconds"] = payload[
                            "tts_first_chunk_seconds"
                        ]
                    await conn.send_json(start_msg)
                if await conn.send_bytes(payload["bytes"]):
                    chunk_count += 1
                    if first_audio_sent_at is None:
                        first_audio_sent_at = time.perf_counter()
                        await conn.send_json(
                            {
                                "type": "audio_first_sent",
                                "session_id": str(session_id),
                                "turn_id": turn_id,
                                "time_to_first_audio_sent_seconds": round(
                                    first_audio_sent_at - turn_start, 4
                                ),
                            }
                        )
                else:
                    cancel_event.set()
            elif kind == "error":
                had_error = True
                await conn.send_error(
                    code=payload["code"],
                    detail=payload["detail"],
                    turn_id=turn_id,
                    recoverable=payload["recoverable"],
                )
            elif kind == "complete":
                completed_payload = payload

        await worker_future

        if audio_started and not conn.closed:
            audio_duration = (
                completed_payload["metrics"]["output_audio_duration_seconds"]
                if completed_payload is not None
                else 0.0
            )
            await conn.send_json(
                {
                    "type": "audio_end",
                    "session_id": str(session_id),
                    "turn_id": turn_id,
                    "audio_duration_seconds": audio_duration,
                    "chunk_count": chunk_count,
                }
            )

        if completed_payload is not None and not had_error and not cancel_event.is_set() and not conn.closed:
            metrics = dict(completed_payload["metrics"])
            metrics["time_to_first_audio_sent_seconds"] = (
                round(first_audio_sent_at - turn_start, 4)
                if first_audio_sent_at is not None
                else None
            )
            await conn.send_json(
                {
                    "type": "turn_completed",
                    "session_id": str(session_id),
                    "turn_id": turn_id,
                    "response": completed_payload["response"],
                    "sources": completed_payload.get("sources", []),
                    "rag": completed_payload.get("rag"),
                    "tool_executions": completed_payload.get("tool_executions", []),
                    "pending_confirmations": completed_payload.get(
                        "pending_confirmations", []
                    ),
                    "tools": completed_payload.get("tools"),
                    "metrics": metrics,
                }
            )
            return audio_started

        return False
    except asyncio.CancelledError:
        cancel_event.set()
        raise
