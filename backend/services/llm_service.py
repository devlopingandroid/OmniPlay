"""LLM inference service supporting stateless agent chat and incremental SSE streaming."""

from __future__ import annotations

import asyncio
from collections.abc import AsyncIterator
from dataclasses import dataclass
import json
import logging
import threading
from typing import Any
from uuid import UUID

import httpx
from sqlalchemy.orm import Session

from backend.core.config import Settings
from backend.schemas.agent import SUPPORTED_LLM_MODELS
from backend.services.agent_service import get_agent_by_id
from backend.services.model_manager import (
    InferenceCapacityError,
    ModelManager,
    ModelUnavailableError,
)

logger = logging.getLogger("voice_ai_platform.llm_service")


class InactiveAgentError(ValueError):
    """Raised when an inference request targets a deactivated agent."""


class UnsupportedAgentConfigError(ValueError):
    """Raised when an agent references an unsupported model or voice."""


@dataclass(frozen=True)
class AgentSnapshot:
    """Immutable copy of database agent settings released before AI inference."""

    id: UUID
    system_prompt: str
    llm_model: str
    stt_model: str
    tts_model: str
    voice: str
    language: str
    temperature: float
    max_tokens: int
    model_profile: str = "fast"
    stt_beam_size: int = 1
    tts_runtime: str = "onnx"
    vocabulary_hints: str | None = None


def load_active_agent_snapshot(
    db: Session,
    agent_id: UUID,
    settings: Settings,
    *,
    owner_id: UUID | None = None,
) -> AgentSnapshot:
    """Fetch an active agent, validate its LLM configuration, and detach from DB."""
    agent = get_agent_by_id(db, agent_id, owner_id=owner_id)
    if not agent.is_active:
        raise InactiveAgentError("Requested agent is inactive.")

    allowed_llms = SUPPORTED_LLM_MODELS | {settings.LLM_MODEL}
    if agent.llm_model not in allowed_llms:
        raise UnsupportedAgentConfigError(
            f"Unsupported llm_model '{agent.llm_model}' on agent."
        )

    snapshot = AgentSnapshot(
        id=agent.id,
        system_prompt=agent.system_prompt,
        llm_model=agent.llm_model,
        stt_model=agent.stt_model,
        tts_model=agent.tts_model,
        voice=agent.voice,
        language=agent.language,
        temperature=agent.temperature,
        max_tokens=agent.max_tokens,
        model_profile=getattr(agent, "model_profile", settings.MODEL_PROFILE),
        stt_beam_size=getattr(agent, "stt_beam_size", settings.STT_BEAM_SIZE),
        tts_runtime=getattr(agent, "tts_runtime", settings.TTS_RUNTIME),
        vocabulary_hints=getattr(agent, "vocabulary_hints", None),
    )
    # Release DB connection before potentially slow AI inference
    db.close()
    return snapshot


def _generate_chat_sync(
    model_manager: ModelManager,
    agent: AgentSnapshot,
    message: str,
) -> tuple[str, dict[str, Any]]:
    llm = model_manager.get_llm()
    try:
        text, metrics = llm.generate_stateless(
            system_prompt=agent.system_prompt,
            user_message=message,
            model=agent.llm_model,
            temperature=agent.temperature,
            max_tokens=agent.max_tokens,
            context_size=model_manager.settings.LLM_CONTEXT_SIZE,
            timeout=model_manager.settings.LLM_REQUEST_TIMEOUT_SECONDS,
        )
    except httpx.TimeoutException as exc:
        raise TimeoutError("Ollama inference request timed out.") from exc
    except (httpx.HTTPError, RuntimeError, ValueError) as exc:
        logger.warning("Ollama inference failure for agent=%s: %s", agent.id, type(exc).__name__)
        raise ModelUnavailableError("Local LLM service is unavailable.") from exc

    if not text:
        raise ModelUnavailableError("Local LLM returned an empty response.")

    return text, metrics


async def generate_agent_reply(
    model_manager: ModelManager,
    agent: AgentSnapshot,
    message: str,
) -> dict[str, Any]:
    """Run stateless single-turn LLM inference off the event loop."""
    response_text, metrics = await model_manager.run_with_capacity(
        _generate_chat_sync,
        model_manager,
        agent,
        message,
        timeout=model_manager.settings.LLM_REQUEST_TIMEOUT_SECONDS,
    )
    return {
        "agent_id": agent.id,
        "response": response_text,
        "model": agent.llm_model,
        "metrics": {
            "ttft_seconds": metrics.get("ttft_seconds", 0.0),
            "total_latency_seconds": metrics.get("total_latency_seconds", 0.0),
        },
    }


def _format_sse(event: str, payload: dict[str, Any]) -> str:
    return f"event: {event}\ndata: {json.dumps(payload)}\n\n"


def start_agent_chat_stream(
    model_manager: ModelManager,
    agent: AgentSnapshot,
    message: str,
    is_disconnected,
) -> AsyncIterator[str]:
    """Acquire inference capacity upfront and stream Ollama tokens as SSE events."""
    if not model_manager.try_acquire_inference_slot():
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
                system_prompt=agent.system_prompt,
                user_message=message,
                model=agent.llm_model,
                temperature=agent.temperature,
                max_tokens=agent.max_tokens,
                context_size=model_manager.settings.LLM_CONTEXT_SIZE,
                timeout=model_manager.settings.LLM_REQUEST_TIMEOUT_SECONDS,
            )
            for item in stream_gen:
                if cancel_event.is_set():
                    break
                _enqueue(item)
        except httpx.TimeoutException:
            _enqueue({"type": "error", "detail": "LLM inference timed out."})
        except (httpx.HTTPError, RuntimeError, ValueError):
            logger.warning("Streaming LLM failure for agent=%s", agent.id)
            _enqueue({"type": "error", "detail": "Local LLM service is unavailable."})
        except Exception:
            logger.exception("Unexpected error during streaming chat.")
            _enqueue({"type": "error", "detail": "Unexpected streaming inference failure."})
        finally:
            if stream_gen is not None:
                try:
                    stream_gen.close()
                except Exception:
                    pass
            model_manager.release_inference_slot()
            _enqueue(None)

    try:
        model_manager.submit_inference(_stream_worker)
    except Exception:
        model_manager.release_inference_slot()
        raise

    async def _sse_generator() -> AsyncIterator[str]:
        try:
            yield _format_sse(
                "start",
                {"agent_id": str(agent.id), "model": agent.llm_model},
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
                            "agent_id": str(agent.id),
                            "model": item.get("model", agent.llm_model),
                            "response": item["content"],
                            "metrics": item["metrics"],
                        },
                    )
                elif event_type == "error":
                    yield _format_sse("error", {"detail": item["detail"]})
        finally:
            cancel_event.set()

    return _sse_generator()
