"""REST API endpoints for tool execution history and atomic single-use human confirmation."""

from __future__ import annotations

import asyncio
from uuid import UUID

from fastapi import APIRouter, Body, Depends, HTTPException, Query, status
from sqlalchemy.orm import Session, sessionmaker

from backend.core.config import Settings, get_settings
from backend.core.database import get_db
from backend.core.dependencies import Principal, require_scopes
from backend.schemas.tool_execution import (
    ToolConfirmationDecisionRequest,
    ToolExecutionListResponse,
    ToolExecutionResponse,
    ToolExecutionStatus,
)
from backend.services.model_manager import ModelManager, get_model_manager
from backend.services.session_service import SessionNotFoundError, get_session_by_id
from backend.services.tool_confirmation_service import (
    ConfirmationConflictError,
    ConfirmationNotFoundError,
    confirm_tool_execution,
    get_tool_execution,
    reject_tool_execution,
)
from backend.services.tool_service import list_tool_executions

router = APIRouter(tags=["Tool Executions"])


def _confirm_sync_with_bind(
    db_bind,
    *,
    execution_id: UUID,
    owner_id: UUID,
    expected_arguments_hash: str | None,
    model_manager: ModelManager,
    settings: Settings,
) -> ToolExecutionResponse:
    sf = sessionmaker(
        bind=db_bind,
        autocommit=False,
        autoflush=False,
        expire_on_commit=False,
    )
    db = sf()
    try:
        outcome = confirm_tool_execution(
            db,
            execution_id=execution_id,
            owner_id=owner_id,
            expected_arguments_hash=expected_arguments_hash,
            model_manager=model_manager,
            settings=settings,
        )
        return ToolExecutionResponse.from_orm_execution(outcome.execution)
    finally:
        db.close()


@router.get(
    "/tool-executions",
    response_model=ToolExecutionListResponse,
    status_code=status.HTTP_200_OK,
    summary="List sanitized tool execution audit history",
)
def list_tool_executions_endpoint(
    agent_id: UUID | None = Query(default=None),
    session_id: UUID | None = Query(default=None),
    status_filter: ToolExecutionStatus | None = Query(default=None, alias="status"),
    limit: int = Query(default=20, ge=1, le=100),
    offset: int = Query(default=0, ge=0),
    principal: Principal = Depends(require_scopes("tools:read")),
    db: Session = Depends(get_db),
) -> ToolExecutionListResponse:
    """List sanitized execution logs strictly scoped to authenticated owner."""
    items, total = list_tool_executions(
        db,
        owner_id=principal.user_id,
        agent_id=agent_id,
        session_id=session_id,
        status_filter=status_filter,
        limit=limit,
        offset=offset,
    )
    return ToolExecutionListResponse(
        items=[ToolExecutionResponse.from_orm_execution(i) for i in items],
        total=total,
        limit=limit,
        offset=offset,
    )


@router.get(
    "/sessions/{session_id}/tool-executions",
    response_model=ToolExecutionListResponse,
    status_code=status.HTTP_200_OK,
    summary="List tool executions belonging to a specific conversation session",
)
def list_session_tool_executions_endpoint(
    session_id: UUID,
    status_filter: ToolExecutionStatus | None = Query(default=None, alias="status"),
    limit: int = Query(default=20, ge=1, le=100),
    offset: int = Query(default=0, ge=0),
    principal: Principal = Depends(require_scopes("sessions:read", "tools:read")),
    db: Session = Depends(get_db),
) -> ToolExecutionListResponse:
    """List sanitized tool executions within an owner-authorized session."""
    try:
        get_session_by_id(db, session_id, owner_id=principal.user_id)
    except SessionNotFoundError as exc:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Session not found.",
        ) from exc

    items, total = list_tool_executions(
        db,
        owner_id=principal.user_id,
        session_id=session_id,
        status_filter=status_filter,
        limit=limit,
        offset=offset,
    )
    return ToolExecutionListResponse(
        items=[ToolExecutionResponse.from_orm_execution(i) for i in items],
        total=total,
        limit=limit,
        offset=offset,
    )


@router.get(
    "/tool-executions/{execution_id}",
    response_model=ToolExecutionResponse,
    status_code=status.HTTP_200_OK,
    summary="Inspect a single tool execution or pending confirmation record",
)
def get_tool_execution_endpoint(
    execution_id: UUID,
    principal: Principal = Depends(require_scopes("tools:read")),
    db: Session = Depends(get_db),
) -> ToolExecutionResponse:
    """Retrieve sanitized metadata and result/summary for an owned execution ID."""
    try:
        row = get_tool_execution(db, execution_id, owner_id=principal.user_id)
    except ConfirmationNotFoundError as exc:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Tool execution not found.",
        ) from exc
    return ToolExecutionResponse.from_orm_execution(row)


@router.post(
    "/tool-executions/{execution_id}/confirm",
    response_model=ToolExecutionResponse,
    status_code=status.HTTP_200_OK,
    summary="Approve and execute a pending confirmation-required tool action once",
)
async def confirm_tool_execution_endpoint(
    execution_id: UUID,
    payload: ToolConfirmationDecisionRequest = Body(
        default_factory=ToolConfirmationDecisionRequest
    ),
    principal: Principal = Depends(require_scopes("tools:execute")),
    db: Session = Depends(get_db),
    settings: Settings = Depends(get_settings),
    model_manager: ModelManager = Depends(get_model_manager),
) -> ToolExecutionResponse:
    """Atomically claim single-use confirmation, recheck permissions, and run off event loop."""
    db_bind = db.get_bind()
    db.rollback()
    db.close()

    try:
        return await asyncio.to_thread(
            _confirm_sync_with_bind,
            db_bind,
            execution_id=execution_id,
            owner_id=principal.user_id,
            expected_arguments_hash=payload.expected_arguments_hash,
            model_manager=model_manager,
            settings=settings,
        )
    except ConfirmationNotFoundError as exc:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Tool execution not found.",
        ) from exc
    except ConfirmationConflictError as exc:
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail=str(exc),
        ) from exc


@router.post(
    "/tool-executions/{execution_id}/reject",
    response_model=ToolExecutionResponse,
    status_code=status.HTTP_200_OK,
    summary="Reject a pending confirmation-required tool action without executing it",
)
def reject_tool_execution_endpoint(
    execution_id: UUID,
    payload: ToolConfirmationDecisionRequest = Body(
        default_factory=ToolConfirmationDecisionRequest
    ),
    principal: Principal = Depends(require_scopes("tools:execute")),
    db: Session = Depends(get_db),
) -> ToolExecutionResponse:
    """Mark a pending action rejected cleanly without contacting external systems."""
    try:
        row = reject_tool_execution(
            db,
            execution_id=execution_id,
            owner_id=principal.user_id,
            reason=payload.reason,
        )
    except ConfirmationNotFoundError as exc:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Tool execution not found.",
        ) from exc
    except ConfirmationConflictError as exc:
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail=str(exc),
        ) from exc
    return ToolExecutionResponse.from_orm_execution(row)
