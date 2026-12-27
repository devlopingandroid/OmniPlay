"""End-to-end Voice-to-Voice inference service (STT -> LLM -> TTS)."""

from __future__ import annotations

import logging
import time
from typing import Any

import httpx

from backend.core.config import Settings
from backend.core.profiles import (
    SUPPORTED_TTS_RUNTIMES,
    validate_stt_language_compatibility,
)
from backend.schemas.agent import (
    SUPPORTED_KOKORO_VOICES,
    SUPPORTED_STT_MODELS,
    SUPPORTED_TTS_MODELS,
)
from backend.services.llm_service import AgentSnapshot, UnsupportedAgentConfigError
from backend.services.model_manager import ModelManager, ModelUnavailableError
from backend.services.stt_service import call_stt_transcribe, normalize_stt_language
from engine.stt import decode_wav_bytes, normalize_vocabulary_hints
from engine.tts import encode_wav_bytes
from engine.voice_normalization import normalize_text_for_speech

logger = logging.getLogger("voice_ai_platform.voice_service")


class EmptyTranscriptionError(ValueError):
    """Raised when uploaded audio yields no usable transcribed text."""


def validate_agent_voice_pipeline_config(
    agent: AgentSnapshot,
    settings: Settings,
) -> None:
    """Verify STT, TTS, runtime, voice, and language compatibility cleanly."""
    allowed_stt = SUPPORTED_STT_MODELS | {settings.STT_MODEL}
    if agent.stt_model not in allowed_stt:
        raise UnsupportedAgentConfigError(
            f"Unsupported stt_model '{agent.stt_model}' on agent."
        )

    allowed_tts = SUPPORTED_TTS_MODELS | {settings.TTS_MODEL}
    if agent.tts_model not in allowed_tts:
        raise UnsupportedAgentConfigError(
            f"Unsupported tts_model '{agent.tts_model}' on agent."
        )

    if agent.tts_runtime not in SUPPORTED_TTS_RUNTIMES:
        raise UnsupportedAgentConfigError(
            f"Unsupported tts_runtime '{agent.tts_runtime}' on agent."
        )

    allowed_voices = SUPPORTED_KOKORO_VOICES | {settings.TTS_VOICE}
    if agent.voice not in allowed_voices:
        raise UnsupportedAgentConfigError(
            f"Unsupported voice '{agent.voice}' on agent."
        )

    try:
        validate_stt_language_compatibility(agent.stt_model, agent.language)
        normalize_vocabulary_hints(
            agent.vocabulary_hints,
            max_chars=settings.STT_MAX_VOCABULARY_CHARS,
        )
    except ValueError as exc:
        raise UnsupportedAgentConfigError(str(exc)) from exc


def _run_voice_pipeline_sync(
    model_manager: ModelManager,
    agent: AgentSnapshot,
    waveform,
    input_duration: float,
    stt_language: str,
    *,
    db_bind: Any = None,
    owner_id: Any = None,
) -> tuple[bytes, dict[str, Any]]:
    from uuid import uuid4

    from backend.schemas.rag import RAGTelemetry
    from backend.schemas.tool_execution import ToolTurnTelemetry
    from backend.services.rag_service import (
        prepare_rag_turn_sync,
        summarize_sources_header,
    )

    pipeline_start = time.perf_counter()

    # 1. Speech-to-Text
    stt = model_manager.get_stt(model_size=agent.stt_model)
    with model_manager.stt_infer_lock:
        stt_result = call_stt_transcribe(
            stt,
            waveform,
            language=stt_language,
            sample_rate=model_manager.settings.AUDIO_SAMPLE_RATE,
            beam_size=agent.stt_beam_size,
            vocabulary_hints=agent.vocabulary_hints,
        )

    user_text = stt_result.get("text", "").strip()
    if not user_text:
        raise EmptyTranscriptionError(
            "No usable speech could be transcribed from the uploaded audio."
        )

    # 2. Optional authorized RAG retrieval + bounded tool execution + LLM inference
    rag_telemetry = RAGTelemetry(rag_enabled=bool(agent.rag_enabled))
    rag_sources: list[Any] = []
    llm_messages: list[dict[str, str]] | None = None
    fallback_reply: str | None = None
    tool_telemetry = ToolTurnTelemetry(
        tools_enabled=bool(agent.tools_enabled),
        policy=agent.tool_execution_policy,
    )
    tool_executions: list[Any] = []
    pending_confirmations: list[Any] = []

    if db_bind is not None and agent.tools_enabled:
        from backend.services.agent_orchestrator import orchestrate_agent_turn_sync

        outcome = orchestrate_agent_turn_sync(
            db_bind=db_bind,
            owner_id=owner_id if owner_id is not None else agent.owner_id,
            agent=agent,
            session_id=None,
            turn_id=str(uuid4()),
            current_user_message=user_text,
            history_messages=[],
            model_manager=model_manager,
            settings=model_manager.settings,
        )
        answer_text = outcome.response_text
        llm_metrics = outcome.llm_metrics
        rag_telemetry = outcome.rag_telemetry
        rag_sources = list(outcome.sources)
        tool_telemetry = outcome.tool_telemetry
        tool_executions = list(outcome.tool_executions)
        pending_confirmations = list(outcome.pending_confirmations)
        if not answer_text:
            raise ModelUnavailableError("Local LLM returned an empty response.")
    else:
        if db_bind is not None and agent.rag_enabled:
            prepared = prepare_rag_turn_sync(
                db_bind=db_bind,
                owner_id=owner_id if owner_id is not None else agent.owner_id,
                agent=agent,
                current_user_message=user_text,
                history_messages=[],
                model_manager=model_manager,
                settings=model_manager.settings,
            )
            rag_telemetry = prepared.telemetry
            rag_sources = list(prepared.sources)
            llm_messages = prepared.built_context.messages
            fallback_reply = prepared.fallback_direct_response

        if fallback_reply is not None:
            answer_text = fallback_reply
            llm_metrics = {"ttft_seconds": 0.0, "total_latency_seconds": 0.0}
        else:
            llm = model_manager.get_llm()
            try:
                if llm_messages is not None:
                    answer_text, llm_metrics = llm.generate_stateless(
                        messages=llm_messages,
                        model=agent.llm_model,
                        temperature=agent.temperature,
                        max_tokens=agent.max_tokens,
                        context_size=model_manager.settings.LLM_CONTEXT_SIZE,
                        timeout=model_manager.settings.LLM_REQUEST_TIMEOUT_SECONDS,
                    )
                else:
                    answer_text, llm_metrics = llm.generate_stateless(
                        system_prompt=agent.system_prompt,
                        user_message=user_text,
                        model=agent.llm_model,
                        temperature=agent.temperature,
                        max_tokens=agent.max_tokens,
                        context_size=model_manager.settings.LLM_CONTEXT_SIZE,
                        timeout=model_manager.settings.LLM_REQUEST_TIMEOUT_SECONDS,
                    )
            except httpx.TimeoutException as exc:
                raise TimeoutError("LLM inference timed out during voice pipeline.") from exc
            except (httpx.HTTPError, RuntimeError, ValueError) as exc:
                logger.warning("LLM stage failed in voice pipeline for agent=%s", agent.id)
                raise ModelUnavailableError("Local LLM service is unavailable.") from exc

            if not answer_text:
                raise ModelUnavailableError("Local LLM returned an empty response.")

    # 3. Text-to-Speech synthesis (normalize spoken text while keeping metadata intact)
    spoken_text = normalize_text_for_speech(answer_text, language=agent.language) or answer_text
    tts = model_manager.get_tts(runtime=agent.tts_runtime)
    with model_manager.tts_infer_lock:
        speech_audio, tts_metrics = tts.synthesize_pcm(
            spoken_text,
            voice=agent.voice,
            speed=1.0,
        )

    wav_bytes = encode_wav_bytes(speech_audio, sample_rate=tts.sample_rate)
    total_latency = time.perf_counter() - pipeline_start

    metrics = {
        "input_duration_seconds": round(input_duration, 4),
        "output_duration_seconds": tts_metrics["audio_duration_seconds"],
        "sample_rate": tts.sample_rate,
        "stt_latency_seconds": stt_result["processing_time_seconds"],
        "llm_ttft_seconds": llm_metrics.get("ttft_seconds", 0.0),
        "llm_latency_seconds": llm_metrics.get("total_latency_seconds", 0.0),
        "tts_latency_seconds": tts_metrics["processing_time_seconds"],
        "total_latency_seconds": round(total_latency, 4),
        "rag_latency_seconds": rag_telemetry.total_retrieval_latency_seconds,
        "rag_grounded": rag_telemetry.grounded,
        "rag_status": rag_telemetry.status,
        "rag_source_count": len(rag_sources),
        "rag_sources_summary": summarize_sources_header(rag_sources),
        "tool_latency_seconds": tool_telemetry.agent_orchestration_latency_seconds,
        "tool_calls_count": len(tool_executions),
        "tool_confirmation_required": bool(pending_confirmations),
        "pending_confirmation_id": (
            str(pending_confirmations[0].execution_id) if pending_confirmations else None
        ),
    }
    return wav_bytes, metrics


async def execute_voice_pipeline(
    model_manager: ModelManager,
    agent: AgentSnapshot,
    raw_wav_bytes: bytes,
    *,
    db_bind: Any = None,
    owner_id: Any = None,
) -> tuple[bytes, dict[str, Any]]:
    """Decode WAV input and execute STT -> (optional RAG) -> LLM -> TTS under bounded concurrency."""
    validate_agent_voice_pipeline_config(agent, model_manager.settings)
    stt_language = normalize_stt_language(agent.language)
    waveform, input_duration = decode_wav_bytes(
        raw_wav_bytes,
        target_sample_rate=model_manager.settings.AUDIO_SAMPLE_RATE,
        max_duration_seconds=model_manager.settings.MAX_AUDIO_DURATION_SECONDS,
    )

    total_timeout = (
        model_manager.settings.STT_TIMEOUT_SECONDS
        + model_manager.settings.LLM_REQUEST_TIMEOUT_SECONDS
        + model_manager.settings.TOOLS_MAX_TOTAL_EXECUTION_SECONDS
        + model_manager.settings.TTS_TIMEOUT_SECONDS
    )

    return await model_manager.run_with_capacity(
        _run_voice_pipeline_sync,
        model_manager,
        agent,
        waveform,
        input_duration,
        stt_language,
        db_bind=db_bind,
        owner_id=owner_id,
        timeout=total_timeout,
    )
