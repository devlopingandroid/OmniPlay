"""Atomic single-use human confirmation lifecycle preventing replay and modified-arg bypasses."""

from __future__ import annotations

import json
import logging
import time
from uuid import UUID

from sqlalchemy import select, update
from sqlalchemy.exc import SQLAlchemyError
from sqlalchemy.orm import Session

from backend.core.config import Settings
from backend.models.agent import Agent
from backend.models.agent_tool import AgentTool
from backend.models.base import utc_now
from backend.models.tool import Tool
from backend.models.tool_execution import ToolExecution
from backend.services.model_manager import ModelManager
from backend.services.tool_executor import ToolExecutionOutcome, execute_persisted_record
from engine.tool_calling import canonical_arguments_hash

logger = logging.getLogger("voice_ai_platform.tool_confirmation")


class ConfirmationNotFoundError(Exception):
    """Raised when a pending execution does not exist or belongs to another owner."""


class ConfirmationConflictError(ValueError):
    """Raised on replay, concurrent confirmation race, expiration, or hash mismatch."""


def get_tool_execution(
    db: Session,
    execution_id: UUID,
    *,
    owner_id: UUID,
) -> ToolExecution:
    """Retrieve one owner-scoped ToolExecution audit record cleanly."""
    row = db.scalar(
        select(ToolExecution).where(
            ToolExecution.id == execution_id,
            ToolExecution.owner_id == owner_id,
        )
    )
    if row is None:
        raise ConfirmationNotFoundError(f"Tool execution {execution_id} not found.")
    return row


def confirm_tool_execution(
    db: Session,
    *,
    execution_id: UUID,
    owner_id: UUID,
    expected_arguments_hash: str | None,
    model_manager: ModelManager,
    settings: Settings,
) -> ToolExecutionOutcome:
    """Atomically claim a single-use pending confirmation, re-check auth, and execute once."""
    now = utc_now()
    existing = get_tool_execution(db, execution_id, owner_id=owner_id)

    if expected_arguments_hash is not None and existing.arguments_hash != expected_arguments_hash:
        raise ConfirmationConflictError(
            "Confirmation arguments hash does not match pending validated arguments."
        )

    if existing.status != "awaiting_confirmation" or existing.confirmation_status != "pending":
        raise ConfirmationConflictError(
            f"Execution is '{existing.status}' and cannot be confirmed again."
        )

    exp = existing.confirmation_expires_at
    if exp is not None:
        exp_utc = exp if exp.tzinfo is not None else exp.replace(tzinfo=now.tzinfo)
        if exp_utc <= now:
            db.execute(
                update(ToolExecution)
                .where(
                    ToolExecution.id == execution_id,
                    ToolExecution.status == "awaiting_confirmation",
                )
                .values(
                    status="expired",
                    confirmation_status="expired",
                    error_message="Pending confirmation expired before approval.",
                    completed_at=now,
                    updated_at=now,
                )
            )
            db.commit()
            raise ConfirmationConflictError("Pending tool confirmation has expired.")

    # Conditional atomic transition prevents two concurrent confirm requests from double-executing.
    try:
        claim = db.execute(
            update(ToolExecution)
            .where(
                ToolExecution.id == execution_id,
                ToolExecution.owner_id == owner_id,
                ToolExecution.status == "awaiting_confirmation",
                ToolExecution.confirmation_status == "pending",
            )
            .values(
                status="executing",
                confirmation_status="confirmed",
                confirmed_by_user_id=owner_id,
                confirmed_at=now,
                started_at=now,
                updated_at=now,
            )
        )
        db.commit()
    except SQLAlchemyError as exc:
        db.rollback()
        raise ConfirmationConflictError("Unable to claim pending confirmation safely.") from exc

    if int(claim.rowcount or 0) != 1:
        raise ConfirmationConflictError(
            "Tool execution confirmation was already claimed, confirmed, or cancelled."
        )

    exec_row = get_tool_execution(db, execution_id, owner_id=owner_id)
    parsed_args = json.loads(exec_row.arguments_json or "{}")
    if canonical_arguments_hash(parsed_args) != exec_row.arguments_hash:
        exec_row.status = "rejected"
        exec_row.error_message = "Stored arguments integrity check failed."
        exec_row.completed_at = utc_now()
        db.commit()
        raise ConfirmationConflictError("Stored arguments integrity mismatch.")

    # Re-check current agent, tool, and active association right before running.
    t_auth0 = time.perf_counter()
    agent = db.scalar(
        select(Agent).where(Agent.id == exec_row.agent_id, Agent.owner_id == owner_id)
    )
    tool = (
        db.scalar(
            select(Tool)
            .join(AgentTool, AgentTool.tool_id == Tool.id)
            .where(
                Tool.id == exec_row.tool_id,
                Tool.owner_id == owner_id,
                Tool.is_active.is_(True),
                AgentTool.agent_id == exec_row.agent_id,
            )
        )
        if exec_row.tool_id is not None
        else None
    )
    auth_s = round(time.perf_counter() - t_auth0, 4)

    if agent is None or not agent.is_active or not agent.tools_enabled or tool is None:
        exec_row.status = "rejected"
        exec_row.error_message = "Tool authorization, attachment, or agent status was revoked before execution."
        exec_row.completed_at = utc_now()
        db.commit()
        db.refresh(exec_row)
        return ToolExecutionOutcome(
            execution=exec_row,
            status="rejected",
            sanitized_result=None,
            error_message=exec_row.error_message,
            confirmation_required=False,
            confirmation_summary=exec_row.confirmation_summary,
            validation_seconds=0.0,
            auth_check_seconds=auth_s,
            execution_seconds=0.0,
            result_processing_seconds=0.0,
        )

    return execute_persisted_record(
        db=db,
        exec_row=exec_row,
        tool=tool,
        validated_args=parsed_args,
        model_manager=model_manager,
        settings=settings,
        validation_seconds=0.0,
        auth_check_seconds=auth_s,
    )


def reject_tool_execution(
    db: Session,
    *,
    execution_id: UUID,
    owner_id: UUID,
    reason: str | None = None,
) -> ToolExecution:
    """Atomically reject a pending confirmation request without executing anything."""
    now = utc_now()
    existing = get_tool_execution(db, execution_id, owner_id=owner_id)
    if existing.status != "awaiting_confirmation" or existing.confirmation_status != "pending":
        raise ConfirmationConflictError(
            f"Execution is '{existing.status}' and cannot be rejected."
        )

    note = (reason or "Rejected by user before execution.").strip()[:300]
    res = db.execute(
        update(ToolExecution)
        .where(
            ToolExecution.id == execution_id,
            ToolExecution.owner_id == owner_id,
            ToolExecution.status == "awaiting_confirmation",
            ToolExecution.confirmation_status == "pending",
        )
        .values(
            status="rejected",
            confirmation_status="rejected",
            error_message=note,
            completed_at=now,
            updated_at=now,
        )
    )
    db.commit()
    if int(res.rowcount or 0) != 1:
        raise ConfirmationConflictError("Pending execution state changed concurrently.")
    return get_tool_execution(db, execution_id, owner_id=owner_id)
