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
    owner_id: UUID | None = None
    rag_enabled: bool = False
    retrieval_top_k: int = 3
    retrieval_min_similarity: float = 0.5
    rag_context_token_budget: int = 700
    knowledge_response_policy: str = "knowledge_only"
    tools_enabled: bool = False
    max_tool_calls_per_turn: int = 3
    tool_execution_policy: str = "confirm_side_effects"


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
        owner_id=getattr(agent, "owner_id", owner_id),
        rag_enabled=bool(getattr(agent, "rag_enabled", settings.RAG_DEFAULT_ENABLED)),
        retrieval_top_k=int(
            getattr(agent, "retrieval_top_k", settings.RETRIEVAL_TOP_K_DEFAULT)
        ),
        retrieval_min_similarity=float(
            getattr(
                agent,
                "retrieval_min_similarity",
                settings.RETRIEVAL_SIMILARITY_THRESHOLD,
            )
        ),
        rag_context_token_budget=int(
            getattr(
                agent,
                "rag_context_token_budget",
                settings.RETRIEVAL_CONTEXT_TOKEN_BUDGET,
            )
        ),
        knowledge_response_policy=str(
            getattr(
                agent,
                "knowledge_response_policy",
                settings.RAG_DEFAULT_POLICY,
            )
        ),
        tools_enabled=bool(
            getattr(agent, "tools_enabled", settings.TOOLS_DEFAULT_ENABLED)
        ),
        max_tool_calls_per_turn=int(
            getattr(
                agent,
                "max_tool_calls_per_turn",
                settings.TOOLS_MAX_CALLS_PER_TURN,
            )
        ),
        tool_execution_policy=str(
            getattr(agent, "tool_execution_policy", "confirm_side_effects")
        ),
    )
    # Release DB connection before potentially slow AI inference
    db.close()
    return snapshot


def _generate_chat_sync(
    model_manager: ModelManager,
    agent: AgentSnapshot,
    message: str,
    *,
    messages: list[dict[str, str]] | None = None,
) -> tuple[str, dict[str, Any]]:
    llm = model_manager.get_llm()
    try:
        if messages is not None:
            text, metrics = llm.generate_stateless(
                messages=messages,
                model=agent.llm_model,
                temperature=agent.temperature,
                max_tokens=agent.max_tokens,
                context_size=model_manager.settings.LLM_CONTEXT_SIZE,
                timeout=model_manager.settings.LLM_REQUEST_TIMEOUT_SECONDS,
            )
        else:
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
    *,
    db_bind: Any = None,
    owner_id: UUID | None = None,
) -> dict[str, Any]:
    """Run stateless single-turn LLM inference off the event loop with optional RAG and tools."""
    from uuid import uuid4

    from backend.schemas.rag import RAGTelemetry
    from backend.schemas.tool_execution import ToolTurnTelemetry
    from backend.services.rag_service import prepare_rag_turn_async

    if db_bind is not None and agent.tools_enabled:
        from backend.services.agent_orchestrator import orchestrate_agent_turn_sync

        effective_owner = owner_id if owner_id is not None else agent.owner_id
        outcome = await model_manager.run_with_capacity(
            orchestrate_agent_turn_sync,
            db_bind=db_bind,
            owner_id=effective_owner,
            agent=agent,
            session_id=None,
            turn_id=str(uuid4()),
            current_user_message=message,
            history_messages=[],
            model_manager=model_manager,
            settings=model_manager.settings,
            timeout=model_manager.settings.LLM_REQUEST_TIMEOUT_SECONDS
            + model_manager.settings.TOOLS_MAX_TOTAL_EXECUTION_SECONDS,
        )
        return {
            "agent_id": agent.id,
            "response": outcome.response_text,
            "model": agent.llm_model,
            "metrics": {
                "ttft_seconds": outcome.llm_metrics.get("ttft_seconds", 0.0),
                "total_latency_seconds": outcome.llm_metrics.get("total_latency_seconds", 0.0),
            },
            "sources": [s.model_dump(mode="json") for s in outcome.sources],
            "rag": outcome.rag_telemetry.model_dump(mode="json"),
            "tool_executions": [t.model_dump(mode="json") for t in outcome.tool_executions],
            "pending_confirmations": [
                p.model_dump(mode="json") for p in outcome.pending_confirmations
            ],
            "tools": outcome.tool_telemetry.model_dump(mode="json"),
        }

    sources_payload: list[dict[str, Any]] = []
    rag_payload: dict[str, Any] = RAGTelemetry(rag_enabled=bool(agent.rag_enabled)).model_dump(
        mode="json"
    )
    default_tools_payload = ToolTurnTelemetry(
        tools_enabled=bool(agent.tools_enabled),
        policy=agent.tool_execution_policy,
    ).model_dump(mode="json")
    built_messages: list[dict[str, str]] | None = None

    if db_bind is not None and agent.rag_enabled:
        prepared = await prepare_rag_turn_async(
            db_bind=db_bind,
            owner_id=owner_id if owner_id is not None else agent.owner_id,
            agent=agent,
            current_user_message=message,
            history_messages=[],
            model_manager=model_manager,
            settings=model_manager.settings,
        )
        sources_payload = [s.model_dump(mode="json") for s in prepared.sources]
        rag_payload = prepared.telemetry.model_dump(mode="json")
        if prepared.fallback_direct_response is not None:
            return {
                "agent_id": agent.id,
                "response": prepared.fallback_direct_response,
                "model": agent.llm_model,
                "metrics": {"ttft_seconds": 0.0, "total_latency_seconds": 0.0},
                "sources": sources_payload,
                "rag": rag_payload,
                "tool_executions": [],
                "pending_confirmations": [],
                "tools": default_tools_payload,
            }
        built_messages = prepared.built_context.messages

    response_text, metrics = await model_manager.run_with_capacity(
        _generate_chat_sync,
        model_manager,
        agent,
        message,
        messages=built_messages,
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
        "sources": sources_payload,
        "rag": rag_payload,
        "tool_executions": [],
        "pending_confirmations": [],
        "tools": default_tools_payload,
    }


def _format_sse(event: str, payload: dict[str, Any]) -> str:
    return f"event: {event}\ndata: {json.dumps(payload)}\n\n"


def _start_agent_tool_chat_stream(
    model_manager: ModelManager,
    agent: AgentSnapshot,
    message: str,
    is_disconnected,
    *,
    db_bind: Any,
    owner_id: UUID | None,
) -> AsyncIterator[str]:
    """Run tool + optional RAG orchestration in worker thread and emit SSE events."""
    from uuid import uuid4

    from backend.services.agent_orchestrator import orchestrate_agent_turn_sync

    if not model_manager.try_acquire_inference_slot():
        raise InferenceCapacityError(
            "Inference service is at capacity. Please retry shortly."
        )

    loop = asyncio.get_running_loop()
    event_queue: asyncio.Queue[dict[str, Any] | None] = asyncio.Queue()
    cancel_event = threading.Event()
    effective_owner = owner_id if owner_id is not None else agent.owner_id

    def _enqueue(item: dict[str, Any] | None) -> None:
        loop.call_soon_threadsafe(event_queue.put_nowait, item)

    def _stream_worker() -> None:
        try:
            outcome = orchestrate_agent_turn_sync(
                db_bind=db_bind,
                owner_id=effective_owner,
                agent=agent,
                session_id=None,
                turn_id=str(uuid4()),
                current_user_message=message,
                history_messages=[],
                model_manager=model_manager,
                settings=model_manager.settings,
                on_rag_events=lambda tel, srcs: _enqueue(
                    {
                        "type": "sources",
                        "sources": [s.model_dump(mode="json") for s in srcs],
                        "rag": tel.model_dump(mode="json"),
                    }
                ),
                on_tool_event=lambda ev_name, payload: _enqueue(
                    {"type": "tool_event", "event": ev_name, "payload": payload}
                ),
                on_text_token=lambda tok: _enqueue({"type": "token", "content": tok}),
                is_cancelled=cancel_event.is_set,
            )
            _enqueue(
                {
                    "type": "done",
                    "model": agent.llm_model,
                    "content": outcome.response_text,
                    "metrics": {
                        "ttft_seconds": outcome.llm_metrics.get("ttft_seconds", 0.0),
                        "total_latency_seconds": outcome.llm_metrics.get(
                            "total_latency_seconds", 0.0
                        ),
                    },
                    "sources": [s.model_dump(mode="json") for s in outcome.sources],
                    "rag": outcome.rag_telemetry.model_dump(mode="json"),
                    "tool_executions": [
                        t.model_dump(mode="json") for t in outcome.tool_executions
                    ],
                    "pending_confirmations": [
                        p.model_dump(mode="json") for p in outcome.pending_confirmations
                    ],
                    "tools": outcome.tool_telemetry.model_dump(mode="json"),
                }
            )
        except httpx.TimeoutException:
            _enqueue({"type": "error", "detail": "LLM inference timed out."})
        except (httpx.HTTPError, ModelUnavailableError, RuntimeError, ValueError):
            logger.warning("Tool streaming LLM failure for agent=%s", agent.id)
            _enqueue({"type": "error", "detail": "Local LLM service is unavailable."})
        except Exception:
            logger.exception("Unexpected error during tool streaming chat.")
            _enqueue({"type": "error", "detail": "Unexpected streaming inference failure."})
        finally:
            model_manager.release_inference_slot()
            _enqueue(None)

    try:
        model_manager.submit_inference(_stream_worker)
    except Exception:
        model_manager.release_inference_slot()
        raise

    async def _sse_generator() -> AsyncIterator[str]:
        try:
            yield _format_sse("start", {"agent_id": str(agent.id), "model": agent.llm_model})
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
                ev_type = item.get("type")
                if ev_type == "sources":
                    yield _format_sse(
                        "sources", {"sources": item["sources"], "rag": item["rag"]}
                    )
                elif ev_type == "tool_event":
                    yield _format_sse(item["event"], item["payload"])
                elif ev_type == "token":
                    yield _format_sse("delta", {"text": item["content"]})
                elif ev_type == "done":
                    yield _format_sse(
                        "done",
                        {
                            "agent_id": str(agent.id),
                            "model": item["model"],
                            "response": item["content"],
                            "metrics": item["metrics"],
                            "sources": item["sources"],
                            "rag": item["rag"],
                            "tool_executions": item["tool_executions"],
                            "pending_confirmations": item["pending_confirmations"],
                            "tools": item["tools"],
                        },
                    )
                elif ev_type == "error":
                    yield _format_sse("error", {"detail": item["detail"]})
        finally:
            cancel_event.set()

    return _sse_generator()


def start_agent_chat_stream(
    model_manager: ModelManager,
    agent: AgentSnapshot,
    message: str,
    is_disconnected,
    *,
    prepared_rag: Any = None,
    db_bind: Any = None,
    owner_id: UUID | None = None,
) -> AsyncIterator[str]:
    """Acquire inference capacity upfront and stream Ollama tokens as SSE events."""
    if agent.tools_enabled and db_bind is not None:
        return _start_agent_tool_chat_stream(
            model_manager,
            agent,
            message,
            is_disconnected,
            db_bind=db_bind,
            owner_id=owner_id,
        )
    sources_payload = (
        [s.model_dump(mode="json") for s in prepared_rag.sources]
        if prepared_rag is not None
        else []
    )
    rag_payload = (
        prepared_rag.telemetry.model_dump(mode="json")
        if prepared_rag is not None
        else None
    )

    if prepared_rag is not None and prepared_rag.fallback_direct_response is not None:
        direct_text = prepared_rag.fallback_direct_response

        async def _direct_sse_generator() -> AsyncIterator[str]:
            yield _format_sse(
                "start",
                {"agent_id": str(agent.id), "model": agent.llm_model},
            )
            if sources_payload or rag_payload is not None:
                yield _format_sse(
                    "sources",
                    {"sources": sources_payload, "rag": rag_payload},
                )
            yield _format_sse("delta", {"text": direct_text})
            yield _format_sse(
                "done",
                {
                    "agent_id": str(agent.id),
                    "model": agent.llm_model,
                    "response": direct_text,
                    "metrics": {"ttft_seconds": 0.0, "total_latency_seconds": 0.0},
                    "sources": sources_payload,
                    "rag": rag_payload,
                },
            )

        return _direct_sse_generator()

    if not model_manager.try_acquire_inference_slot():
        raise InferenceCapacityError(
            "Inference service is at capacity. Please retry shortly."
        )

    loop = asyncio.get_running_loop()
    event_queue: asyncio.Queue[dict[str, Any] | None] = asyncio.Queue()
    cancel_event = threading.Event()
    built_messages = (
        prepared_rag.built_context.messages if prepared_rag is not None else None
    )

    def _enqueue(item: dict[str, Any] | None) -> None:
        loop.call_soon_threadsafe(event_queue.put_nowait, item)

    def _stream_worker() -> None:
        stream_gen = None
        try:
            llm = model_manager.get_llm()
            if built_messages is not None:
                stream_gen = llm.stream_stateless(
                    messages=built_messages,
                    model=agent.llm_model,
                    temperature=agent.temperature,
                    max_tokens=agent.max_tokens,
                    context_size=model_manager.settings.LLM_CONTEXT_SIZE,
                    timeout=model_manager.settings.LLM_REQUEST_TIMEOUT_SECONDS,
                )
            else:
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
            if sources_payload or rag_payload is not None:
                yield _format_sse(
                    "sources",
                    {"sources": sources_payload, "rag": rag_payload},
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
                    done_payload: dict[str, Any] = {
                        "agent_id": str(agent.id),
                        "model": item.get("model", agent.llm_model),
                        "response": item["content"],
                        "metrics": item["metrics"],
                        "sources": sources_payload,
                    }
                    if rag_payload is not None:
                        done_payload["rag"] = rag_payload
                    yield _format_sse("done", done_payload)
                elif event_type == "error":
                    yield _format_sse("error", {"detail": item["detail"]})
        finally:
            cancel_event.set()

    return _sse_generator()
