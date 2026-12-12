"""Stateful multi-turn conversation orchestration for chat, SSE, and voice."""

from __future__ import annotations

import asyncio
from collections.abc import AsyncIterator
import json
import logging
import threading
import time
from typing import Any
from uuid import UUID

import httpx
from sqlalchemy import func, select
from sqlalchemy.exc import SQLAlchemyError
from sqlalchemy.orm import Session, sessionmaker

from backend.core.config import Settings
from backend.models.message import Message
from backend.models.session import ConversationSession
from backend.schemas.agent import SUPPORTED_LLM_MODELS
from backend.services.context_manager import (
    BuiltContext,
    ContextManager,
    apply_assistant_identity_boundary,
)
from backend.services.llm_service import (
    AgentSnapshot,
    InactiveAgentError,
    UnsupportedAgentConfigError,
)
from backend.services.model_manager import (
    InferenceCapacityError,
    ModelManager,
    ModelUnavailableError,
)
from backend.services.session_service import (
    InvalidSessionStateError,
    SessionBusyError,
    SessionLockManager,
    SessionNotFoundError,
    SessionServiceError,
    get_session_by_id,
)
from backend.services.stt_service import call_stt_transcribe, normalize_stt_language
from backend.services.voice_service import (
    EmptyTranscriptionError,
    validate_agent_voice_pipeline_config,
)
from engine.stt import decode_wav_bytes
from engine.tts import encode_wav_bytes

logger = logging.getLogger("voice_ai_platform.conversation_service")


def _extract_session_snapshot(
    session_obj: ConversationSession,
    settings: Settings,
) -> AgentSnapshot:
    """Resolve immutable session configuration snapshot with agent fallback."""
    agent = session_obj.agent
    if agent is None or not agent.is_active:
        raise InactiveAgentError(
            "Agent associated with this session is inactive."
        )

    llm_model = session_obj.snapshot_llm_model or agent.llm_model
    if llm_model not in (SUPPORTED_LLM_MODELS | {settings.LLM_MODEL}):
        raise UnsupportedAgentConfigError(
            f"Unsupported llm_model '{llm_model}' on session configuration."
        )

    return AgentSnapshot(
        id=agent.id,
        system_prompt=session_obj.snapshot_system_prompt or agent.system_prompt,
        llm_model=llm_model,
        stt_model=session_obj.snapshot_stt_model or agent.stt_model,
        tts_model=session_obj.snapshot_tts_model or agent.tts_model,
        voice=session_obj.snapshot_voice or agent.voice,
        language=session_obj.snapshot_language or agent.language,
        temperature=(
            session_obj.snapshot_temperature
            if session_obj.snapshot_temperature is not None
            else agent.temperature
        ),
        max_tokens=(
            session_obj.snapshot_max_tokens
            if session_obj.snapshot_max_tokens is not None
            else agent.max_tokens
        ),
        model_profile=(
            session_obj.snapshot_model_profile
            or getattr(agent, "model_profile", settings.MODEL_PROFILE)
        ),
        stt_beam_size=(
            session_obj.snapshot_stt_beam_size
            if session_obj.snapshot_stt_beam_size is not None
            else getattr(agent, "stt_beam_size", settings.STT_BEAM_SIZE)
        ),
        tts_runtime=(
            session_obj.snapshot_tts_runtime
            or getattr(agent, "tts_runtime", settings.TTS_RUNTIME)
        ),
        vocabulary_hints=(
            session_obj.snapshot_vocabulary_hints
            if session_obj.snapshot_vocabulary_hints is not None
            else getattr(agent, "vocabulary_hints", None)
        ),
    )


def _load_chronological_history(
    db: Session,
    session_id: UUID,
) -> list[dict[str, str]]:
    """Load plain role/content dicts before releasing the SQLAlchemy session."""
    stmt = (
        select(Message)
        .where(Message.session_id == session_id)
        .order_by(
            Message.sequence_number.asc(),
            Message.created_at.asc(),
            Message.id.asc(),
        )
    )
    rows = db.execute(stmt).scalars().all()
    return [{"role": row.role, "content": row.content} for row in rows]


def _prepare_session_state(
    db: Session,
    session_id: UUID,
    settings: Settings,
    *,
    owner_id: UUID | None = None,
    validate_voice: bool = False,
) -> tuple[AgentSnapshot, list[dict[str, str]], Any]:
    """Validate session & agent, load history, and release the read transaction."""
    session_obj = get_session_by_id(db, session_id, owner_id=owner_id)
    if session_obj.status != "active":
        raise InvalidSessionStateError(
            f"Session is '{session_obj.status}' and cannot accept new messages."
        )

    snapshot = _extract_session_snapshot(session_obj, settings)
    if validate_voice:
        validate_agent_voice_pipeline_config(snapshot, settings)

    history = _load_chronological_history(db, session_id)
    db_bind = db.get_bind()

    # Release SQLite connection/read transaction before AI inference
    db.rollback()
    db.close()
    return snapshot, history, db_bind


def _persist_turn_atomic(
    db_bind: Any,
    session_id: UUID,
    user_text: str,
    assistant_text: str,
) -> None:
    """Persist user and assistant messages in one short atomic transaction."""
    session_factory = sessionmaker(
        bind=db_bind,
        autocommit=False,
        autoflush=False,
        expire_on_commit=False,
    )
    write_db = session_factory()
    try:
        session_obj = write_db.get(ConversationSession, session_id)
        if session_obj is None:
            raise SessionNotFoundError(f"Session {session_id} not found.")
        if session_obj.status != "active":
            raise InvalidSessionStateError(
                f"Session became '{session_obj.status}' before turn persistence."
            )

        max_seq_stmt = select(
            func.coalesce(func.max(Message.sequence_number), 0)
        ).where(Message.session_id == session_id)
        max_seq = int(write_db.execute(max_seq_stmt).scalar_one())

        user_msg = Message(
            session_id=session_id,
            sequence_number=max_seq + 1,
            role="user",
            content=user_text,
        )
        assistant_msg = Message(
            session_id=session_id,
            sequence_number=max_seq + 2,
            role="assistant",
            content=assistant_text,
        )
        write_db.add_all([user_msg, assistant_msg])
        write_db.commit()
    except (SessionNotFoundError, InvalidSessionStateError):
        write_db.rollback()
        raise
    except SQLAlchemyError as exc:
        write_db.rollback()
        logger.error("Failed to persist turn for session id=%s.", session_id)
        raise SessionServiceError("Failed to persist conversation turn.") from exc
    finally:
        write_db.close()


def _execute_chat_turn_sync(
    model_manager: ModelManager,
    lock_manager: SessionLockManager,
    session_id: UUID,
    snapshot: AgentSnapshot,
    built_context: BuiltContext,
    user_message: str,
    db_bind: Any,
) -> dict[str, Any]:
    try:
        llm = model_manager.get_llm()
        try:
            answer_text, metrics = llm.generate_stateless(
                messages=built_context.messages,
                model=snapshot.llm_model,
                temperature=snapshot.temperature,
                max_tokens=snapshot.max_tokens,
                context_size=model_manager.settings.LLM_CONTEXT_SIZE,
                timeout=model_manager.settings.LLM_REQUEST_TIMEOUT_SECONDS,
            )
        except httpx.TimeoutException as exc:
            raise TimeoutError("Ollama inference request timed out.") from exc
        except (httpx.HTTPError, RuntimeError, ValueError) as exc:
            logger.warning("LLM failure for session=%s: %s", session_id, type(exc).__name__)
            raise ModelUnavailableError("Local LLM service is unavailable.") from exc

        if not answer_text:
            raise ModelUnavailableError("Local LLM returned an empty response.")

        _persist_turn_atomic(db_bind, session_id, user_message, answer_text)

        return {
            "session_id": session_id,
            "agent_id": snapshot.id,
            "response": answer_text,
            "model": snapshot.llm_model,
            "metrics": {
                "ttft_seconds": metrics.get("ttft_seconds", 0.0),
                "total_latency_seconds": metrics.get("total_latency_seconds", 0.0),
            },
            "context": {
                "estimated_prompt_tokens": built_context.estimated_prompt_tokens,
                "prompt_budget_tokens": built_context.prompt_budget_tokens,
                "included_history_messages": built_context.included_history_messages,
                "trimmed_history_messages": built_context.trimmed_history_messages,
                "is_token_count_estimated": built_context.is_token_count_estimated,
            },
        }
    finally:
        lock_manager.release(session_id)


async def execute_session_chat_turn(
    *,
    db: Session,
    model_manager: ModelManager,
    lock_manager: SessionLockManager,
    session_id: UUID,
    user_message: str,
    owner_id: UUID | None = None,
) -> dict[str, Any]:
    """Run one stateful chat turn with bounded context and per-session locking."""
    if not lock_manager.acquire(session_id):
        raise SessionBusyError(
            "Another conversation turn is already in progress for this session."
        )

    try:
        snapshot, history, db_bind = _prepare_session_state(
            db,
            session_id,
            model_manager.settings,
            owner_id=owner_id,
        )
        built_context = ContextManager(settings=model_manager.settings).build(
            system_prompt=apply_assistant_identity_boundary(snapshot.system_prompt),
            history_messages=history,
            current_user_message=user_message,
            max_output_tokens=snapshot.max_tokens,
        )
    except Exception:
        lock_manager.release(session_id)
        raise

    # From here, _execute_chat_turn_sync owns releasing lock_manager in its finally block,
    # ensuring timeouts do not prematurely release the lock while inference is running.
    try:
        return await model_manager.run_with_capacity(
            _execute_chat_turn_sync,
            model_manager,
            lock_manager,
            session_id,
            snapshot,
            built_context,
            user_message,
            db_bind,
            timeout=model_manager.settings.LLM_REQUEST_TIMEOUT_SECONDS,
        )
    except InferenceCapacityError:
        lock_manager.release(session_id)
        raise


def _format_sse(event: str, payload: dict[str, Any]) -> str:
    return f"event: {event}\ndata: {json.dumps(payload)}\n\n"


def start_session_chat_stream(
    *,
    db: Session,
    model_manager: ModelManager,
    lock_manager: SessionLockManager,
    session_id: UUID,
    user_message: str,
    is_disconnected,
    owner_id: UUID | None = None,
) -> AsyncIterator[str]:
    """Acquire session and inference guards, stream SSE tokens, and persist on completion."""
    if not lock_manager.acquire(session_id):
        raise SessionBusyError(
            "Another conversation turn is already in progress for this session."
        )

    try:
        snapshot, history, db_bind = _prepare_session_state(
            db,
            session_id,
            model_manager.settings,
            owner_id=owner_id,
        )
        built_context = ContextManager(settings=model_manager.settings).build(
            system_prompt=apply_assistant_identity_boundary(snapshot.system_prompt),
            history_messages=history,
            current_user_message=user_message,
            max_output_tokens=snapshot.max_tokens,
        )
    except Exception:
        lock_manager.release(session_id)
        raise

    if not model_manager.try_acquire_inference_slot():
        lock_manager.release(session_id)
        raise InferenceCapacityError(
            "Inference service is at capacity. Please retry shortly."
        )

    loop = asyncio.get_running_loop()
    event_queue: asyncio.Queue[dict[str, Any] | None] = asyncio.Queue()
    cancel_event = threading.Event()

    def _enqueue(item: dict[str, Any] | None) -> None:
        loop.call_soon_threadsafe(event_queue.put_nowait, item)

    def _stream_worker() -> None:
        stream_gen = None
        try:
            llm = model_manager.get_llm()
            stream_gen = llm.stream_stateless(
                messages=built_context.messages,
                model=snapshot.llm_model,
                temperature=snapshot.temperature,
                max_tokens=snapshot.max_tokens,
                context_size=model_manager.settings.LLM_CONTEXT_SIZE,
                timeout=model_manager.settings.LLM_REQUEST_TIMEOUT_SECONDS,
            )
            for item in stream_gen:
                if cancel_event.is_set():
                    break

                if item.get("type") == "done":
                    full_answer = item.get("content", "").strip()
                    if not full_answer:
                        _enqueue({
                            "type": "error",
                            "detail": "Local LLM returned an empty response.",
                        })
                        break
                    # Persist completed turn atomically BEFORE emitting done event.
                    _persist_turn_atomic(
                        db_bind,
                        session_id,
                        user_message,
                        full_answer,
                    )
                    item["content"] = full_answer
                    _enqueue(item)
                    break

                _enqueue(item)
        except httpx.TimeoutException:
            _enqueue({"type": "error", "detail": "LLM inference timed out."})
        except (httpx.HTTPError, RuntimeError, ValueError, SessionServiceError):
            logger.warning("Streaming turn failed for session=%s", session_id)
            _enqueue({"type": "error", "detail": "Streaming inference failed."})
        except Exception:
            logger.exception("Unexpected error during stateful streaming chat.")
            _enqueue({"type": "error", "detail": "Unexpected streaming inference failure."})
        finally:
            if stream_gen is not None:
                try:
                    stream_gen.close()
                except Exception:
                    pass
            model_manager.release_inference_slot()
            lock_manager.release(session_id)
            _enqueue(None)

    try:
        model_manager.submit_inference(_stream_worker)
    except Exception:
        model_manager.release_inference_slot()
        lock_manager.release(session_id)
        raise

    async def _sse_generator() -> AsyncIterator[str]:
        try:
            yield _format_sse(
                "start",
                {
                    "session_id": str(session_id),
                    "agent_id": str(snapshot.id),
                    "model": snapshot.llm_model,
                },
            )
            while True:
                if await is_disconnected():
                    cancel_event.set()
                    break

                try:
                    item = await asyncio.wait_for(event_queue.get(), timeout=0.5)
                except TimeoutError:
                    continue

                if item is None:
                    break

                event_type = item.get("type")
                if event_type == "token":
                    yield _format_sse("delta", {"text": item["content"]})
                elif event_type == "done":
                    yield _format_sse(
                        "done",
                        {
                            "session_id": str(session_id),
                            "agent_id": str(snapshot.id),
                            "model": item.get("model", snapshot.llm_model),
                            "response": item["content"],
                            "metrics": item["metrics"],
                            "context": {
                                "estimated_prompt_tokens": built_context.estimated_prompt_tokens,
                                "prompt_budget_tokens": built_context.prompt_budget_tokens,
                                "included_history_messages": built_context.included_history_messages,
                                "trimmed_history_messages": built_context.trimmed_history_messages,
                                "is_token_count_estimated": built_context.is_token_count_estimated,
                            },
                        },
                    )
                elif event_type == "error":
                    yield _format_sse("error", {"detail": item["detail"]})
        finally:
            cancel_event.set()

    return _sse_generator()


def _execute_voice_turn_sync(
    model_manager: ModelManager,
    lock_manager: SessionLockManager,
    session_id: UUID,
    snapshot: AgentSnapshot,
    history: list[dict[str, str]],
    waveform,
    input_duration: float,
    stt_language: str,
    db_bind: Any,
) -> tuple[bytes, dict[str, Any]]:
    try:
        pipeline_start = time.perf_counter()

        # 1. Speech-to-Text
        stt = model_manager.get_stt(model_size=snapshot.stt_model)
        with model_manager.stt_infer_lock:
            stt_result = call_stt_transcribe(
                stt,
                waveform,
                language=stt_language,
                sample_rate=model_manager.settings.AUDIO_SAMPLE_RATE,
                beam_size=snapshot.stt_beam_size,
                vocabulary_hints=snapshot.vocabulary_hints,
            )

        user_text = stt_result.get("text", "").strip()
        if not user_text:
            raise EmptyTranscriptionError(
                "No usable speech could be transcribed from the uploaded audio."
            )

        # 2. Build bounded session context using recognized user transcript
        built_context = ContextManager(settings=model_manager.settings).build(
            system_prompt=apply_assistant_identity_boundary(snapshot.system_prompt),
            history_messages=history,
            current_user_message=user_text,
            max_output_tokens=snapshot.max_tokens,
        )

        # 3. Agent-configured Ollama LLM
        llm = model_manager.get_llm()
        try:
            answer_text, llm_metrics = llm.generate_stateless(
                messages=built_context.messages,
                model=snapshot.llm_model,
                temperature=snapshot.temperature,
                max_tokens=snapshot.max_tokens,
                context_size=model_manager.settings.LLM_CONTEXT_SIZE,
                timeout=model_manager.settings.LLM_REQUEST_TIMEOUT_SECONDS,
            )
        except httpx.TimeoutException as exc:
            raise TimeoutError("LLM inference timed out during voice turn.") from exc
        except (httpx.HTTPError, RuntimeError, ValueError) as exc:
            logger.warning("LLM stage failed for voice session=%s", session_id)
            raise ModelUnavailableError("Local LLM service is unavailable.") from exc

        if not answer_text:
            raise ModelUnavailableError("Local LLM returned an empty response.")

        # 4. Kokoro TTS synthesis
        tts = model_manager.get_tts(runtime=snapshot.tts_runtime)
        with model_manager.tts_infer_lock:
            speech_audio, tts_metrics = tts.synthesize_pcm(
                answer_text,
                voice=snapshot.voice,
                speed=1.0,
            )

        wav_bytes = encode_wav_bytes(speech_audio, sample_rate=tts.sample_rate)

        # 5. Persist completed turn atomically in SQLite
        _persist_turn_atomic(db_bind, session_id, user_text, answer_text)

        total_latency = time.perf_counter() - pipeline_start
        metrics = {
            "session_id": session_id,
            "agent_id": snapshot.id,
            "input_duration_seconds": round(input_duration, 4),
            "output_duration_seconds": tts_metrics["audio_duration_seconds"],
            "sample_rate": tts.sample_rate,
            "stt_latency_seconds": stt_result["processing_time_seconds"],
            "llm_ttft_seconds": llm_metrics.get("ttft_seconds", 0.0),
            "llm_latency_seconds": llm_metrics.get("total_latency_seconds", 0.0),
            "tts_latency_seconds": tts_metrics["processing_time_seconds"],
            "total_latency_seconds": round(total_latency, 4),
        }
        return wav_bytes, metrics
    finally:
        lock_manager.release(session_id)


async def execute_session_voice_turn(
    *,
    db: Session,
    model_manager: ModelManager,
    lock_manager: SessionLockManager,
    session_id: UUID,
    raw_wav_bytes: bytes,
    owner_id: UUID | None = None,
) -> tuple[bytes, dict[str, Any]]:
    """Run Uploaded WAV -> STT -> Session Context -> LLM -> TTS -> WAV + DB persist."""
    if not lock_manager.acquire(session_id):
        raise SessionBusyError(
            "Another conversation turn is already in progress for this session."
        )

    try:
        snapshot, history, db_bind = _prepare_session_state(
            db,
            session_id,
            model_manager.settings,
            owner_id=owner_id,
            validate_voice=True,
        )
        stt_language = normalize_stt_language(snapshot.language)
        waveform, input_duration = decode_wav_bytes(
            raw_wav_bytes,
            target_sample_rate=model_manager.settings.AUDIO_SAMPLE_RATE,
            max_duration_seconds=model_manager.settings.MAX_AUDIO_DURATION_SECONDS,
        )
    except Exception:
        lock_manager.release(session_id)
        raise

    total_timeout = (
        model_manager.settings.STT_TIMEOUT_SECONDS
        + model_manager.settings.LLM_REQUEST_TIMEOUT_SECONDS
        + model_manager.settings.TTS_TIMEOUT_SECONDS
    )

    try:
        return await model_manager.run_with_capacity(
            _execute_voice_turn_sync,
            model_manager,
            lock_manager,
            session_id,
            snapshot,
            history,
            waveform,
            input_duration,
            stt_language,
            db_bind,
            timeout=total_timeout,
        )
    except InferenceCapacityError:
        lock_manager.release(session_id)
        raise
