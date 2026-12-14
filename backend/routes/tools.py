"""REST API endpoints for managing declarative tools and agent-tool bindings."""

from __future__ import annotations

from uuid import UUID

from fastapi import APIRouter, Depends, HTTPException, Query, Response, status
from sqlalchemy.orm import Session

from backend.core.config import Settings, get_settings
from backend.core.database import get_db
from backend.core.dependencies import Principal, require_scopes
from backend.schemas.tool import (
    AgentToolAttachRequest,
    AgentToolListResponse,
    BuiltinToolSpecResponse,
    ToolCreate,
    ToolListResponse,
    ToolResponse,
    ToolType,
    ToolUpdate,
)
from backend.services.agent_service import AgentNotFoundError
from backend.services.credential_service import (
    CredentialNotFoundError,
    CredentialRevokedError,
)
from backend.services.tool_registry import BUILTIN_TOOL_REGISTRY
from backend.services.tool_service import (
    HttpToolConfigError,
    SSRFSecurityError,
    ToolConflictError,
    ToolInactiveError,
    ToolNotFoundError,
    ToolServiceError,
    ToolValidationError,
    attach_tool_to_agent,
    create_tool,
    delete_or_deactivate_tool,
    detach_tool_from_agent,
    get_tool,
    list_agent_tools,
    list_tools,
    update_tool,
)

router = APIRouter(tags=["Tools"])


@router.get(
    "/tools/builtins",
    response_model=list[BuiltinToolSpecResponse],
    status_code=status.HTTP_200_OK,
    summary="List approved built-in tool handlers and schemas",
)
def list_builtin_tools_endpoint(
    _principal: Principal = Depends(require_scopes("tools:read")),
) -> list[BuiltinToolSpecResponse]:
    """Expose curated built-in handlers that developers can instantiate safely."""
    return [
        BuiltinToolSpecResponse(
            handler_name=spec.handler_name,
            name=spec.default_name,
            display_name=spec.display_name,
            description=spec.description,
            risk_classification=spec.risk_classification,  # type: ignore[arg-type]
            requires_confirmation=spec.requires_confirmation,
            is_synthetic_demo=spec.is_synthetic_demo,
            parameters_schema=spec.parameters_schema,
        )
        for spec in BUILTIN_TOOL_REGISTRY.values()
    ]


@router.post(
    "/tools",
    response_model=ToolResponse,
    status_code=status.HTTP_201_CREATED,
    summary="Register an owner-scoped declarative tool (`builtin`, `http`, or `webhook`)",
)
def create_tool_endpoint(
    payload: ToolCreate,
    principal: Principal = Depends(require_scopes("tools:write")),
    db: Session = Depends(get_db),
    settings: Settings = Depends(get_settings),
) -> ToolResponse:
    """Validate schema, SSRF host allowlist, and execution config, then persist a tool."""
    try:
        row = create_tool(
            db,
            owner_id=principal.user_id,
            payload=payload,
            settings=settings,
        )
    except ToolConflictError as exc:
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail=str(exc),
        ) from exc
    except CredentialNotFoundError as exc:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=str(exc),
        ) from exc
    except (
        ToolValidationError,
        HttpToolConfigError,
        SSRFSecurityError,
        CredentialRevokedError,
        ValueError,
    ) as exc:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
            detail=str(exc),
        ) from exc
    except ToolServiceError as exc:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Failed to create tool.",
        ) from exc
    return ToolResponse.from_orm_tool(row)


@router.get(
    "/tools",
    response_model=ToolListResponse,
    status_code=status.HTTP_200_OK,
    summary="List owned tools with pagination and filtering",
)
def list_tools_endpoint(
    limit: int = Query(default=20, ge=1, le=100),
    offset: int = Query(default=0, ge=0),
    tool_type: ToolType | None = Query(default=None),
    is_active: bool | None = Query(default=None),
    principal: Principal = Depends(require_scopes("tools:read")),
    db: Session = Depends(get_db),
) -> ToolListResponse:
    """List tools belonging to the authenticated principal deterministically."""
    items, total = list_tools(
        db,
        owner_id=principal.user_id,
        limit=limit,
        offset=offset,
        tool_type=tool_type,
        is_active=is_active,
    )
    return ToolListResponse(
        items=[ToolResponse.from_orm_tool(item) for item in items],
        total=total,
        limit=limit,
        offset=offset,
    )


@router.get(
    "/tools/{tool_id}",
    response_model=ToolResponse,
    status_code=status.HTTP_200_OK,
    summary="Retrieve a declarative tool definition by UUID",
)
def get_tool_endpoint(
    tool_id: UUID,
    principal: Principal = Depends(require_scopes("tools:read")),
    db: Session = Depends(get_db),
) -> ToolResponse:
    """Retrieve one owner-scoped tool record."""
    try:
        row = get_tool(db, tool_id, owner_id=principal.user_id)
    except ToolNotFoundError as exc:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Tool not found.",
        ) from exc
    return ToolResponse.from_orm_tool(row)


@router.patch(
    "/tools/{tool_id}",
    response_model=ToolResponse,
    status_code=status.HTTP_200_OK,
    summary="Partially update a declarative tool configuration",
)
def update_tool_endpoint(
    tool_id: UUID,
    payload: ToolUpdate,
    principal: Principal = Depends(require_scopes("tools:write")),
    db: Session = Depends(get_db),
    settings: Settings = Depends(get_settings),
) -> ToolResponse:
    """Update tool schema, HTTP config, confirmation flags, or active status."""
    try:
        row = update_tool(
            db,
            tool_id,
            payload,
            owner_id=principal.user_id,
            settings=settings,
        )
    except (ToolNotFoundError, CredentialNotFoundError) as exc:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=str(exc),
        ) from exc
    except (
        ToolValidationError,
        HttpToolConfigError,
        SSRFSecurityError,
        CredentialRevokedError,
        ValueError,
    ) as exc:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
            detail=str(exc),
        ) from exc
    return ToolResponse.from_orm_tool(row)


@router.delete(
    "/tools/{tool_id}",
    status_code=status.HTTP_204_NO_CONTENT,
    summary="Delete or deactivate a tool preserving execution audit history",
)
def delete_tool_endpoint(
    tool_id: UUID,
    principal: Principal = Depends(require_scopes("tools:write")),
    db: Session = Depends(get_db),
) -> Response:
    """Soft-deactivate tools with historical executions or delete unused tools."""
    try:
        delete_or_deactivate_tool(db, tool_id, owner_id=principal.user_id)
    except ToolNotFoundError as exc:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Tool not found.",
        ) from exc
    return Response(status_code=status.HTTP_204_NO_CONTENT)


@router.post(
    "/agents/{agent_id}/tools",
    response_model=ToolResponse,
    status_code=status.HTTP_201_CREATED,
    summary="Attach an active tool to an owned active agent",
)
def attach_agent_tool_endpoint(
    agent_id: UUID,
    payload: AgentToolAttachRequest,
    principal: Principal = Depends(require_scopes("agents:write", "tools:write")),
    db: Session = Depends(get_db),
) -> ToolResponse:
    """Bind an owned active tool to an owned active agent cleanly."""
    try:
        attach_tool_to_agent(
            db,
            agent_id=agent_id,
            tool_id=payload.tool_id,
            owner_id=principal.user_id,
        )
        tool = get_tool(db, payload.tool_id, owner_id=principal.user_id)
    except (AgentNotFoundError, ToolNotFoundError) as exc:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=str(exc),
        ) from exc
    except ToolInactiveError as exc:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
            detail=str(exc),
        ) from exc
    except ToolConflictError as exc:
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail=str(exc),
        ) from exc
    return ToolResponse.from_orm_tool(tool)


@router.get(
    "/agents/{agent_id}/tools",
    response_model=AgentToolListResponse,
    status_code=status.HTTP_200_OK,
    summary="List tools attached to an owned agent",
)
def list_agent_tools_endpoint(
    agent_id: UUID,
    only_active: bool = Query(default=False),
    principal: Principal = Depends(require_scopes("agents:read", "tools:read")),
    db: Session = Depends(get_db),
) -> AgentToolListResponse:
    """List tools currently bound to `agent_id` cleanly."""
    try:
        tools = list_agent_tools(
            db,
            agent_id=agent_id,
            owner_id=principal.user_id,
            only_active=only_active,
        )
    except AgentNotFoundError as exc:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Agent not found.",
        ) from exc
    return AgentToolListResponse(
        agent_id=agent_id,
        items=[ToolResponse.from_orm_tool(t) for t in tools],
        total=len(tools),
    )


@router.delete(
    "/agents/{agent_id}/tools/{tool_id}",
    status_code=status.HTTP_204_NO_CONTENT,
    summary="Detach a tool from an owned agent",
)
def detach_agent_tool_endpoint(
    agent_id: UUID,
    tool_id: UUID,
    principal: Principal = Depends(require_scopes("agents:write", "tools:write")),
    db: Session = Depends(get_db),
) -> Response:
    """Remove tool binding from `agent_id` without deleting historical executions."""
    try:
        detach_tool_from_agent(
            db,
            agent_id=agent_id,
            tool_id=tool_id,
            owner_id=principal.user_id,
        )
    except (AgentNotFoundError, ToolNotFoundError) as exc:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=str(exc),
        ) from exc
    return Response(status_code=status.HTTP_204_NO_CONTENT)
