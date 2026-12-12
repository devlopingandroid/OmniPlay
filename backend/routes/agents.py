"""REST API endpoints for managing custom Voice AI agents."""

from uuid import UUID

from fastapi import APIRouter, Depends, HTTPException, Query, Response, status
from sqlalchemy.orm import Session

from backend.core.config import Settings, get_settings
from backend.core.database import get_db
from backend.core.dependencies import Principal, require_scopes
from backend.schemas.agent import (
    AgentCreate,
    AgentListResponse,
    AgentResponse,
    AgentUpdate,
)
from backend.services import agent_service
from backend.services.agent_service import AgentNotFoundError, AgentServiceError

router = APIRouter(prefix="/agents", tags=["Agents"])


@router.post(
    "",
    response_model=AgentResponse,
    status_code=status.HTTP_201_CREATED,
    summary="Create a custom Voice AI agent",
    description=(
        "Persist a new custom Voice AI agent configuration in the database. "
        "Centralized settings defaults are applied for omitted model or voice fields. "
        "This endpoint stores configuration only and does not load AI models."
    ),
    responses={
        status.HTTP_422_UNPROCESSABLE_CONTENT: {
            "description": "Invalid agent configuration or unsupported model selection.",
        },
        status.HTTP_500_INTERNAL_SERVER_ERROR: {
            "description": "Database transaction failure.",
        },
    },
)
def create_agent(
    payload: AgentCreate,
    principal: Principal = Depends(require_scopes("agents:write")),
    db: Session = Depends(get_db),
    settings: Settings = Depends(get_settings),
) -> AgentResponse:
    """Create and persist a new Voice AI agent."""
    try:
        agent = agent_service.create_agent(
            db,
            payload,
            settings=settings,
            owner_id=principal.user_id,
        )
    except ValueError as exc:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
            detail=str(exc),
        ) from exc
    except AgentServiceError as exc:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Failed to create agent due to a database error.",
        ) from exc

    return AgentResponse.model_validate(agent)


@router.get(
    "",
    response_model=AgentListResponse,
    status_code=status.HTTP_200_OK,
    summary="List configured Voice AI agents",
    description=(
        "Return a paginated list of agents ordered deterministically by newest first. "
        "Inactive (soft-deleted) agents are excluded by default unless "
        "`is_active=false` or `include_inactive=true` is specified."
    ),
    responses={
        status.HTTP_422_UNPROCESSABLE_CONTENT: {
            "description": "Invalid pagination or filter parameters.",
        },
        status.HTTP_500_INTERNAL_SERVER_ERROR: {
            "description": "Database query failure.",
        },
    },
)
def list_agents(
    limit: int = Query(
        default=20,
        ge=1,
        le=100,
        description="Maximum number of agents to return (1 to 100).",
    ),
    offset: int = Query(
        default=0,
        ge=0,
        description="Number of matching agents to skip for pagination.",
    ),
    search: str | None = Query(
        default=None,
        min_length=1,
        max_length=100,
        description="Case-insensitive substring filter applied to agent name.",
    ),
    is_active: bool | None = Query(
        default=None,
        description=(
            "Filter explicitly by active status. When omitted, inactive agents "
            "are excluded unless `include_inactive=true`."
        ),
    ),
    include_inactive: bool = Query(
        default=False,
        description=(
            "Include deactivated agents alongside active agents when `is_active` "
            "is not specified."
        ),
    ),
    principal: Principal = Depends(require_scopes("agents:read")),
    db: Session = Depends(get_db),
) -> AgentListResponse:
    """List paginated agents with optional name search and active filtering."""
    try:
        items, total = agent_service.list_agents(
            db,
            owner_id=principal.user_id,
            limit=limit,
            offset=offset,
            search=search,
            is_active=is_active,
            include_inactive=include_inactive,
        )
    except ValueError as exc:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
            detail=str(exc),
        ) from exc
    except AgentServiceError as exc:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Failed to retrieve agents due to a database error.",
        ) from exc

    return AgentListResponse(
        items=[AgentResponse.model_validate(item) for item in items],
        total=total,
        limit=limit,
        offset=offset,
    )


@router.get(
    "/{agent_id}",
    response_model=AgentResponse,
    status_code=status.HTTP_200_OK,
    summary="Retrieve a Voice AI agent by UUID",
    description=(
        "Retrieve full agent configuration by UUID. Inactive (soft-deleted) agents "
        "remain retrievable by ID so administrators can inspect history or reactivate "
        "them via `PATCH /api/v1/agents/{agent_id}`."
    ),
    responses={
        status.HTTP_404_NOT_FOUND: {"description": "Agent not found."},
        status.HTTP_422_UNPROCESSABLE_CONTENT: {"description": "Invalid UUID format."},
        status.HTTP_500_INTERNAL_SERVER_ERROR: {"description": "Database query failure."},
    },
)
def get_agent(
    agent_id: UUID,
    principal: Principal = Depends(require_scopes("agents:read")),
    db: Session = Depends(get_db),
) -> AgentResponse:
    """Retrieve a single Voice AI agent by UUID."""
    try:
        agent = agent_service.get_agent_by_id(
            db,
            agent_id,
            owner_id=principal.user_id,
        )
    except AgentNotFoundError as exc:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Agent not found.",
        ) from exc
    except ValueError as exc:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
            detail=str(exc),
        ) from exc
    except AgentServiceError as exc:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Failed to retrieve agent due to a database error.",
        ) from exc

    return AgentResponse.model_validate(agent)


@router.patch(
    "/{agent_id}",
    response_model=AgentResponse,
    status_code=status.HTTP_200_OK,
    summary="Partially update a Voice AI agent",
    description=(
        "Update only explicitly provided fields on an existing agent while preserving "
        "`id` and `created_at`. Explicit null values for required fields are rejected. "
        "Set `{\"is_active\": true}` to reactivate a soft-deleted agent."
    ),
    responses={
        status.HTTP_404_NOT_FOUND: {"description": "Agent not found."},
        status.HTTP_422_UNPROCESSABLE_CONTENT: {
            "description": "Invalid UUID or invalid partial update payload.",
        },
        status.HTTP_500_INTERNAL_SERVER_ERROR: {
            "description": "Database transaction failure.",
        },
    },
)
def update_agent(
    agent_id: UUID,
    payload: AgentUpdate,
    principal: Principal = Depends(require_scopes("agents:write")),
    db: Session = Depends(get_db),
) -> AgentResponse:
    """Partially update an existing Voice AI agent."""
    try:
        agent = agent_service.update_agent(
            db,
            agent_id,
            payload,
            owner_id=principal.user_id,
        )
    except AgentNotFoundError as exc:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Agent not found.",
        ) from exc
    except ValueError as exc:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
            detail=str(exc),
        ) from exc
    except AgentServiceError as exc:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Failed to update agent due to a database error.",
        ) from exc

    return AgentResponse.model_validate(agent)


@router.delete(
    "/{agent_id}",
    status_code=status.HTTP_204_NO_CONTENT,
    summary="Soft-delete (deactivate) a Voice AI agent",
    description=(
        "Soft-delete an agent by setting `is_active = false`. Physical database deletion "
        "is never performed so historical conversation sessions and messages remain intact. "
        "Repeated calls on an already inactive agent are idempotent and return HTTP 204. "
        "To reactivate, send `PATCH /api/v1/agents/{agent_id}` with `{\"is_active\": true}`."
    ),
    responses={
        status.HTTP_204_NO_CONTENT: {
            "description": "Agent deactivated (or already inactive).",
        },
        status.HTTP_404_NOT_FOUND: {"description": "Agent not found."},
        status.HTTP_422_UNPROCESSABLE_CONTENT: {"description": "Invalid UUID format."},
        status.HTTP_500_INTERNAL_SERVER_ERROR: {
            "description": "Database transaction failure.",
        },
    },
)
def delete_agent(
    agent_id: UUID,
    principal: Principal = Depends(require_scopes("agents:write")),
    db: Session = Depends(get_db),
) -> Response:
    """Deactivate an agent without deleting historical conversation data."""
    try:
        agent_service.deactivate_agent(db, agent_id, owner_id=principal.user_id)
    except AgentNotFoundError as exc:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Agent not found.",
        ) from exc
    except ValueError as exc:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
            detail=str(exc),
        ) from exc
    except AgentServiceError as exc:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Failed to deactivate agent due to a database error.",
        ) from exc

    return Response(status_code=status.HTTP_204_NO_CONTENT)
