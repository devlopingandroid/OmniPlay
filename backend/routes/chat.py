"""Stateless and SSE streaming AI Chat endpoints backed by agent configuration."""

import logging

from fastapi import APIRouter, Depends, HTTPException, Request, status
from fastapi.responses import StreamingResponse
from sqlalchemy.orm import Session

from backend.core.database import get_db
from backend.core.dependencies import Principal, require_scopes
from backend.schemas.chat import ChatRequest, ChatResponse
from backend.services.agent_service import AgentNotFoundError, AgentServiceError
from backend.services.llm_service import (
    InactiveAgentError,
    UnsupportedAgentConfigError,
    generate_agent_reply,
    load_active_agent_snapshot,
    start_agent_chat_stream,
)
from backend.services.model_manager import (
    InferenceCapacityError,
    ModelManager,
    ModelUnavailableError,
    get_model_manager,
)

logger = logging.getLogger("voice_ai_platform.routes.chat")

router = APIRouter(tags=["AI Chat"])


@router.post(
    "/chat",
    response_model=ChatResponse,
    status_code=status.HTTP_200_OK,
    summary="Generate a stateless AI chat response for an agent",
    description=(
        "Load the requested active agent configuration from the database, release the "
        "database transaction, and execute stateless single-turn inference via local Ollama."
    ),
    responses={
        status.HTTP_404_NOT_FOUND: {"description": "Agent not found."},
        status.HTTP_422_UNPROCESSABLE_CONTENT: {
            "description": "Inactive agent, invalid request, or unsupported model.",
        },
        status.HTTP_429_TOO_MANY_REQUESTS: {
            "description": "Inference capacity exceeded.",
        },
        status.HTTP_503_SERVICE_UNAVAILABLE: {
            "description": "Ollama service or configured LLM unavailable.",
        },
        status.HTTP_504_GATEWAY_TIMEOUT: {
            "description": "LLM inference request timed out.",
        },
        status.HTTP_500_INTERNAL_SERVER_ERROR: {
            "description": "Unexpected internal server error.",
        },
    },
)
async def chat_endpoint(
    payload: ChatRequest,
    principal: Principal = Depends(require_scopes("inference:execute")),
    db: Session = Depends(get_db),
    model_manager: ModelManager = Depends(get_model_manager),
) -> ChatResponse:
    """Execute stateless single-turn chat using a database-configured agent."""
    try:
        db_bind = db.get_bind()
        agent = load_active_agent_snapshot(
            db,
            payload.agent_id,
            model_manager.settings,
            owner_id=principal.user_id,
        )
        result = await generate_agent_reply(
            model_manager,
            agent,
            payload.message,
            db_bind=db_bind,
            owner_id=principal.user_id,
        )
    except AgentNotFoundError as exc:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Agent not found.",
        ) from exc
    except (InactiveAgentError, UnsupportedAgentConfigError) as exc:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
            detail=str(exc),
        ) from exc
    except AgentServiceError as exc:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Failed to load agent configuration.",
        ) from exc
    except InferenceCapacityError as exc:
        raise HTTPException(
            status_code=status.HTTP_429_TOO_MANY_REQUESTS,
            detail=str(exc),
        ) from exc
    except ModelUnavailableError as exc:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail=str(exc),
        ) from exc
    except TimeoutError as exc:
        raise HTTPException(
            status_code=status.HTTP_504_GATEWAY_TIMEOUT,
            detail="LLM inference request timed out.",
        ) from exc
    except Exception as exc:
        logger.exception("Unexpected error during chat inference.")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Unexpected error during chat inference.",
        ) from exc

    return ChatResponse(**result)


@router.post(
    "/chat/stream",
    status_code=status.HTTP_200_OK,
    summary="Stream an AI chat response using Server-Sent Events (SSE)",
    description=(
        "Incrementally streams Ollama tokens via `text/event-stream` (`start`, `delta`, "
        "`done`, `error` events). Because this uses HTTP POST, browser clients should "
        "consume it via the Fetch API (`response.body.getReader()`) or a streaming HTTP "
        "client rather than native `EventSource`."
    ),
    responses={
        status.HTTP_200_OK: {
            "content": {"text/event-stream": {}},
            "description": "SSE stream emitting start, delta, done, or error events.",
        },
        status.HTTP_404_NOT_FOUND: {"description": "Agent not found."},
        status.HTTP_422_UNPROCESSABLE_CONTENT: {
            "description": "Inactive agent, invalid request, or unsupported model.",
        },
        status.HTTP_429_TOO_MANY_REQUESTS: {
            "description": "Inference capacity exceeded.",
        },
        status.HTTP_500_INTERNAL_SERVER_ERROR: {
            "description": "Unexpected internal server error.",
        },
    },
)
async def chat_stream_endpoint(
    payload: ChatRequest,
    request: Request,
    principal: Principal = Depends(require_scopes("inference:execute")),
    db: Session = Depends(get_db),
    model_manager: ModelManager = Depends(get_model_manager),
) -> StreamingResponse:
    """Stream agent-configured Ollama tokens incrementally over SSE."""
    try:
        from backend.services.rag_service import prepare_rag_turn_async

        db_bind = db.get_bind()
        agent = load_active_agent_snapshot(
            db,
            payload.agent_id,
            model_manager.settings,
            owner_id=principal.user_id,
        )
        prepared_rag = None
        if agent.rag_enabled and not agent.tools_enabled:
            prepared_rag = await prepare_rag_turn_async(
                db_bind=db_bind,
                owner_id=principal.user_id,
                agent=agent,
                current_user_message=payload.message,
                history_messages=[],
                model_manager=model_manager,
                settings=model_manager.settings,
            )
        stream_iterator = start_agent_chat_stream(
            model_manager,
            agent,
            payload.message,
            is_disconnected=request.is_disconnected,
            prepared_rag=prepared_rag,
            db_bind=db_bind,
            owner_id=principal.user_id,
        )
    except AgentNotFoundError as exc:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Agent not found.",
        ) from exc
    except (InactiveAgentError, UnsupportedAgentConfigError) as exc:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
            detail=str(exc),
        ) from exc
    except AgentServiceError as exc:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Failed to load agent configuration.",
        ) from exc
    except InferenceCapacityError as exc:
        raise HTTPException(
            status_code=status.HTTP_429_TOO_MANY_REQUESTS,
            detail=str(exc),
        ) from exc
    except Exception as exc:
        logger.exception("Unexpected error starting streaming chat.")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Unexpected error starting chat stream.",
        ) from exc

    return StreamingResponse(
        stream_iterator,
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "X-Accel-Buffering": "no",
        },
    )
