"""Service layer for declarative Tool CRUD, agent-tool associations, and execution logs."""

from __future__ import annotations

from datetime import timedelta
import json
import logging
from typing import Any
from uuid import UUID

from sqlalchemy import delete, func, select
from sqlalchemy.exc import IntegrityError, SQLAlchemyError
from sqlalchemy.orm import Session

from backend.core.config import Settings
from backend.models.agent_tool import AgentTool
from backend.models.base import utc_now
from backend.models.tool import TOOL_RISK_CLASSIFICATIONS, Tool
from backend.models.tool_execution import ToolExecution
from backend.schemas.tool import ToolCreate, ToolUpdate
from backend.services.agent_service import get_agent_by_id
from backend.services.credential_service import (
    CredentialRevokedError,
    get_credential,
)
from backend.services.http_tool_service import (
    HttpToolConfigError,
    SSRFSecurityError,
    validate_http_execution_config,
)
from backend.services.tool_registry import get_builtin_tool_spec
from engine.tool_calling import ToolValidationError, validate_tool_schema

logger = logging.getLogger("voice_ai_platform.tool_service")


class ToolNotFoundError(Exception):
    """Raised when the requested tool does not exist or belongs to another owner."""


class ToolConflictError(ValueError):
    """Raised on duplicate tool names or duplicate agent-tool bindings."""


class ToolInactiveError(ValueError):
    """Raised when attempting to attach or run an inactive tool or inactive agent."""


class ToolServiceError(Exception):
    """Raised on sanitized database errors during tool management."""


def _validate_execution_config(
    *,
    tool_type: str,
    execution_config: dict[str, Any],
    risk_classification: str,
    requires_confirmation: bool | None,
    credential_id: UUID | None,
    owner_id: UUID,
    db: Session,
    settings: Settings,
) -> tuple[dict[str, Any], str, bool]:
    if not isinstance(execution_config, dict):
        raise ToolValidationError("execution_config must be a JSON object.")
    # Explicitly forbid embedded Python / shell payloads in DB config.
    forbidden_keys = {"code", "source", "python", "script", "shell", "command"}
    if any(str(k).lower() in forbidden_keys for k in execution_config):
        raise ToolValidationError(
            "Executable source code or shell commands cannot be stored in tools."
        )

    if tool_type == "builtin":
        handler_name = str(execution_config.get("handler_name") or "").strip()
        spec = get_builtin_tool_spec(handler_name)
        if spec is None:
            raise ToolValidationError(
                f"Unapproved built-in tool handler '{handler_name}'."
            )
        if credential_id is not None:
            raise ToolValidationError("Built-in tools cannot reference external credentials.")
        eff_risk = (
            spec.risk_classification
            if risk_classification in TOOL_RISK_CLASSIFICATIONS
            else "side_effect"
        )
        # Built-in handlers keep at least registry-defined safety posture.
        if spec.risk_classification == "side_effect":
            eff_risk = "side_effect"
        eff_confirm = (
            True
            if eff_risk == "side_effect" or spec.requires_confirmation
            else bool(requires_confirmation if requires_confirmation is not None else False)
        )
        return {"handler_name": spec.handler_name}, eff_risk, eff_confirm

    if credential_id is not None:
        cred = get_credential(db, credential_id, owner_id=owner_id)
        if not cred.is_active or cred.revoked_at is not None:
            raise CredentialRevokedError(
                "Cannot bind an inactive or revoked credential to a tool."
            )

    cleaned_http, eff_risk, eff_confirm = validate_http_execution_config(
        execution_config,
        tool_type=tool_type,
        risk_classification=risk_classification,
        requires_confirmation=requires_confirmation,
        settings=settings,
    )
    return cleaned_http, eff_risk, eff_confirm


def create_tool(
    db: Session,
    *,
    owner_id: UUID,
    payload: ToolCreate,
    settings: Settings,
) -> Tool:
    """Validate schema, execution config, and SSRF allowlists, then create an owner-scoped tool."""
    schema = validate_tool_schema(
        payload.name,
        payload.parameters_schema,
        max_schema_bytes=settings.TOOLS_MAX_SCHEMA_BYTES,
    )
    cleaned_cfg, eff_risk, eff_confirm = _validate_execution_config(
        tool_type=payload.tool_type,
        execution_config=payload.execution_config,
        risk_classification=payload.risk_classification,
        requires_confirmation=payload.requires_confirmation,
        credential_id=payload.credential_id,
        owner_id=owner_id,
        db=db,
        settings=settings,
    )

    row = Tool(
        owner_id=owner_id,
        name=payload.name,
        display_name=payload.display_name,
        description=payload.description,
        tool_type=payload.tool_type,
        parameters_schema_json=json.dumps(schema, sort_keys=True),
        execution_config_json=json.dumps(cleaned_cfg, sort_keys=True),
        credential_id=payload.credential_id,
        risk_classification=eff_risk,
        requires_confirmation=eff_confirm,
        timeout_seconds=min(float(payload.timeout_seconds), float(settings.TOOLS_MAX_TIMEOUT_SECONDS)),
        is_active=payload.is_active,
    )
    try:
        db.add(row)
        db.commit()
        db.refresh(row)
    except IntegrityError as exc:
        db.rollback()
        raise ToolConflictError(f"A tool named '{payload.name}' already exists.") from exc
    except SQLAlchemyError as exc:
        db.rollback()
        logger.error("Database failure creating tool for owner=%s.", owner_id)
        raise ToolServiceError("Unable to create tool.") from exc

    logger.info("Created tool id=%s name=%s type=%s", row.id, row.name, row.tool_type)
    return row


def list_tools(
    db: Session,
    *,
    owner_id: UUID,
    limit: int = 20,
    offset: int = 0,
    tool_type: str | None = None,
    is_active: bool | None = None,
) -> tuple[list[Tool], int]:
    """List owner-scoped tools in deterministic order with optional type/active filters."""
    filters = [Tool.owner_id == owner_id]
    if tool_type is not None:
        filters.append(Tool.tool_type == tool_type)
    if is_active is not None:
        filters.append(Tool.is_active.is_(is_active))
    try:
        total = int(db.execute(select(func.count(Tool.id)).where(*filters)).scalar_one())
        items = list(
            db.execute(
                select(Tool)
                .where(*filters)
                .order_by(Tool.created_at.desc(), Tool.name.asc(), Tool.id.asc())
                .limit(limit)
                .offset(offset)
            )
            .scalars()
            .all()
        )
    except SQLAlchemyError as exc:
        raise ToolServiceError("Unable to retrieve tools.") from exc
    return items, total


def get_tool(db: Session, tool_id: UUID, *, owner_id: UUID) -> Tool:
    """Retrieve an owner-scoped tool record by UUID."""
    try:
        row = db.scalar(
            select(Tool).where(Tool.id == tool_id, Tool.owner_id == owner_id)
        )
    except SQLAlchemyError as exc:
        raise ToolServiceError("Unable to retrieve tool.") from exc
    if row is None:
        raise ToolNotFoundError(f"Tool {tool_id} not found.")
    return row


def update_tool(
    db: Session,
    tool_id: UUID,
    payload: ToolUpdate,
    *,
    owner_id: UUID,
    settings: Settings,
) -> Tool:
    """Partially update and re-validate tool config or active state safely."""
    row = get_tool(db, tool_id, owner_id=owner_id)
    updates = payload.model_dump(exclude_unset=True)
    if not updates:
        return row

    next_schema = (
        validate_tool_schema(
            row.name,
            updates["parameters_schema"],
            max_schema_bytes=settings.TOOLS_MAX_SCHEMA_BYTES,
        )
        if "parameters_schema" in updates and updates["parameters_schema"] is not None
        else json.loads(row.parameters_schema_json)
    )
    next_cfg_raw = (
        updates["execution_config"]
        if "execution_config" in updates and updates["execution_config"] is not None
        else json.loads(row.execution_config_json)
    )
    next_cred = (
        updates["credential_id"]
        if "credential_id" in updates
        else row.credential_id
    )
    next_risk = (
        updates["risk_classification"]
        if "risk_classification" in updates and updates["risk_classification"] is not None
        else row.risk_classification
    )
    next_confirm = (
        updates["requires_confirmation"]
        if "requires_confirmation" in updates
        else row.requires_confirmation
    )

    cleaned_cfg, eff_risk, eff_confirm = _validate_execution_config(
        tool_type=row.tool_type,
        execution_config=next_cfg_raw,
        risk_classification=next_risk,
        requires_confirmation=next_confirm,
        credential_id=next_cred,
        owner_id=owner_id,
        db=db,
        settings=settings,
    )

    if "display_name" in updates and updates["display_name"] is not None:
        row.display_name = updates["display_name"].strip()
    if "description" in updates and updates["description"] is not None:
        row.description = updates["description"].strip()
    row.parameters_schema_json = json.dumps(next_schema, sort_keys=True)
    row.execution_config_json = json.dumps(cleaned_cfg, sort_keys=True)
    row.credential_id = next_cred
    row.risk_classification = eff_risk
    row.requires_confirmation = eff_confirm
    if "timeout_seconds" in updates and updates["timeout_seconds"] is not None:
        row.timeout_seconds = min(
            float(updates["timeout_seconds"]),
            float(settings.TOOLS_MAX_TIMEOUT_SECONDS),
        )
    if "is_active" in updates and updates["is_active"] is not None:
        row.is_active = bool(updates["is_active"])
    row.updated_at = utc_now()

    try:
        db.commit()
        db.refresh(row)
    except SQLAlchemyError as exc:
        db.rollback()
        raise ToolServiceError("Unable to update tool.") from exc
    return row


def delete_or_deactivate_tool(
    db: Session,
    tool_id: UUID,
    *,
    owner_id: UUID,
) -> str:
    """Soft-deactivate tools preserving audit history; hard-delete only when unused."""
    row = get_tool(db, tool_id, owner_id=owner_id)
    has_history = (
        db.scalar(
            select(ToolExecution.id).where(ToolExecution.tool_id == row.id).limit(1)
        )
        is not None
    )
    try:
        if has_history:
            row.is_active = False
            row.updated_at = utc_now()
            db.commit()
            return "deactivated"
        db.delete(row)
        db.commit()
        return "deleted"
    except SQLAlchemyError as exc:
        db.rollback()
        raise ToolServiceError("Unable to delete tool.") from exc


def attach_tool_to_agent(
    db: Session,
    *,
    agent_id: UUID,
    tool_id: UUID,
    owner_id: UUID,
) -> AgentTool:
    """Bind an active same-owner tool to an active agent cleanly."""
    agent = get_agent_by_id(db, agent_id, owner_id=owner_id)
    if not agent.is_active:
        raise ToolInactiveError("Cannot attach tools to an inactive agent.")
    tool = get_tool(db, tool_id, owner_id=owner_id)
    if not tool.is_active:
        raise ToolInactiveError("Cannot attach an inactive tool to an agent.")

    existing = db.scalar(
        select(AgentTool).where(
            AgentTool.agent_id == agent.id,
            AgentTool.tool_id == tool.id,
        )
    )
    if existing is not None:
        raise ToolConflictError("Tool is already attached to this agent.")

    link = AgentTool(agent_id=agent.id, tool_id=tool.id)
    try:
        db.add(link)
        db.commit()
        db.refresh(link)
    except IntegrityError as exc:
        db.rollback()
        raise ToolConflictError("Tool is already attached to this agent.") from exc
    except SQLAlchemyError as exc:
        db.rollback()
        raise ToolServiceError("Unable to attach tool to agent.") from exc
    return link


def list_agent_tools(
    db: Session,
    *,
    agent_id: UUID,
    owner_id: UUID,
    only_active: bool = False,
) -> list[Tool]:
    """List tools currently bound to an owned agent deterministically."""
    agent = get_agent_by_id(db, agent_id, owner_id=owner_id)
    filters = [
        AgentTool.agent_id == agent.id,
        Tool.owner_id == owner_id,
    ]
    if only_active:
        filters.append(Tool.is_active.is_(True))
    stmt = (
        select(Tool)
        .join(AgentTool, AgentTool.tool_id == Tool.id)
        .where(*filters)
        .order_by(AgentTool.created_at.asc(), Tool.name.asc(), Tool.id.asc())
    )
    return list(db.execute(stmt).scalars().all())


def detach_tool_from_agent(
    db: Session,
    *,
    agent_id: UUID,
    tool_id: UUID,
    owner_id: UUID,
) -> None:
    """Remove association between an agent and a tool cleanly."""
    agent = get_agent_by_id(db, agent_id, owner_id=owner_id)
    tool = get_tool(db, tool_id, owner_id=owner_id)
    link = db.scalar(
        select(AgentTool).where(
            AgentTool.agent_id == agent.id,
            AgentTool.tool_id == tool.id,
        )
    )
    if link is None:
        raise ToolNotFoundError("Tool is not associated with this agent.")
    try:
        db.delete(link)
        db.commit()
    except SQLAlchemyError as exc:
        db.rollback()
        raise ToolServiceError("Unable to detach tool from agent.") from exc


def list_tool_executions(
    db: Session,
    *,
    owner_id: UUID,
    agent_id: UUID | None = None,
    session_id: UUID | None = None,
    status_filter: str | None = None,
    limit: int = 20,
    offset: int = 0,
) -> tuple[list[ToolExecution], int]:
    """List sanitized execution audit logs strictly scoped to authenticated owner."""
    filters = [ToolExecution.owner_id == owner_id]
    if agent_id is not None:
        filters.append(ToolExecution.agent_id == agent_id)
    if session_id is not None:
        filters.append(ToolExecution.session_id == session_id)
    if status_filter is not None:
        filters.append(ToolExecution.status == status_filter)
    try:
        total = int(
            db.execute(select(func.count(ToolExecution.id)).where(*filters)).scalar_one()
        )
        items = list(
            db.execute(
                select(ToolExecution)
                .where(*filters)
                .order_by(ToolExecution.created_at.desc(), ToolExecution.id.asc())
                .limit(limit)
                .offset(offset)
            )
            .scalars()
            .all()
        )
    except SQLAlchemyError as exc:
        raise ToolServiceError("Unable to retrieve tool execution history.") from exc
    return items, total


def cleanup_expired_tool_executions(
    db: Session,
    *,
    retention_days: int,
) -> int:
    """Purge historical completed tool execution rows older than `retention_days`."""
    cutoff = utc_now() - timedelta(days=max(1, int(retention_days)))
    try:
        res = db.execute(
            delete(ToolExecution).where(
                ToolExecution.created_at < cutoff,
                ToolExecution.status != "awaiting_confirmation",
            )
        )
        db.commit()
        return int(res.rowcount or 0)
    except SQLAlchemyError as exc:
        db.rollback()
        raise ToolServiceError("Unable to clean up old execution records.") from exc


__all__ = [
    "HttpToolConfigError",
    "SSRFSecurityError",
    "ToolConflictError",
    "ToolInactiveError",
    "ToolNotFoundError",
    "ToolServiceError",
    "ToolValidationError",
    "attach_tool_to_agent",
    "cleanup_expired_tool_executions",
    "create_tool",
    "delete_or_deactivate_tool",
    "detach_tool_from_agent",
    "get_tool",
    "list_agent_tools",
    "list_tool_executions",
    "list_tools",
    "update_tool",
]
