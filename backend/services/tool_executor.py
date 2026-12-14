"""Unified controlled tool execution service with permission re-checks and sanitization."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import timedelta
import json
import logging
import time
from typing import Any
from uuid import UUID, uuid4

from sqlalchemy import select
from sqlalchemy.orm import Session

from backend.core.config import Settings
from backend.models.agent import Agent
from backend.models.agent_tool import AgentTool
from backend.models.base import utc_now
from backend.models.tool import Tool
from backend.models.tool_execution import ToolExecution, validate_tool_execution_transition
from backend.services.http_tool_service import (
    HttpToolExecutionError,
    HttpToolUnknownOutcomeError,
    SSRFSecurityError,
    execute_http_or_webhook_tool,
)
from backend.services.model_manager import ModelManager
from backend.services.tool_registry import BuiltinExecutionContext, BuiltinToolError, execute_builtin_tool
from engine.tool_calling import ToolValidationError, validate_tool_arguments

logger = logging.getLogger("voice_ai_platform.tool_executor")

_SECRET_LIKE_KEYS = frozenset(
    {"authorization", "api_key", "secret", "password", "token", "encrypted_secret"}
)


@dataclass(frozen=True)
class ToolExecutionOutcome:
    """Outcome of processing a single LLM-proposed tool invocation."""

    execution: ToolExecution
    status: str
    sanitized_result: Any | None
    error_message: str | None
    confirmation_required: bool
    confirmation_summary: str | None
    validation_seconds: float
    auth_check_seconds: float
    execution_seconds: float
    result_processing_seconds: float


def sanitize_tool_output(
    payload: Any,
    *,
    max_chars: int = 4000,
) -> tuple[Any, str]:
    """Strip secret-like keys defensively and bound serialized tool output size."""
    def _clean(obj: Any, depth: int = 0) -> Any:
        if depth > 6:
            return "..."
        if isinstance(obj, dict):
            return {
                str(k): _clean(v, depth + 1)
                for k, v in obj.items()
                if str(k).lower() not in _SECRET_LIKE_KEYS
            }
        if isinstance(obj, list):
            return [_clean(item, depth + 1) for item in obj[:50]]
        if isinstance(obj, str):
            return obj[:2000]
        return obj

    cleaned = _clean(payload)
    encoded = json.dumps(cleaned, ensure_ascii=False, separators=(",", ":"))
    if len(encoded) > max_chars:
        summary = {"truncated": True, "preview": encoded[: max(200, max_chars - 64)]}
        return summary, json.dumps(summary, ensure_ascii=False, separators=(",", ":"))
    return cleaned, encoded


def _format_confirmation_summary(tool: Tool, args: dict[str, Any]) -> str:
    compact_args = ", ".join(f"{k}={args[k]!r}" for k in sorted(args.keys()))
    if len(compact_args) > 220:
        compact_args = f"{compact_args[:217]}..."
    return (
        f"Confirm action '{tool.display_name}' ({tool.name}) with "
        f"{compact_args or 'no arguments'}."
    )


def _requires_human_confirmation(*, tool: Tool, tool_execution_policy: str) -> bool:
    if tool_execution_policy == "confirm_all":
        return True
    if tool.risk_classification != "read_only" or tool.requires_confirmation:
        return True
    return False


def _sanitize_tool_error(exc: Exception) -> str:
    msg = str(exc).strip()
    if not msg:
        return f"Tool execution error ({type(exc).__name__})."
    return msg[:400]


def run_tool_invocation(
    *,
    db: Session,
    owner_id: UUID,
    agent_id: UUID,
    session_id: UUID | None,
    turn_id: str | None,
    tool_call_id: str,
    tool_name: str,
    raw_arguments: Any,
    tool_execution_policy: str,
    model_manager: ModelManager,
    settings: Settings,
) -> ToolExecutionOutcome:
    """Validate arguments, check live permissions/policy, and execute or create pending confirmation."""
    t_auth0 = time.perf_counter()

    # Re-verify current DB authorization independently of snapshot or LLM prompt!
    agent = db.scalar(
        select(Agent).where(Agent.id == agent_id, Agent.owner_id == owner_id)
    )
    if agent is None or not agent.is_active or not agent.tools_enabled:
        auth_s = round(time.perf_counter() - t_auth0, 4)
        exec_row = ToolExecution(
            owner_id=owner_id,
            agent_id=agent_id,
            session_id=session_id,
            tool_id=None,
            tool_name=tool_name[:64],
            tool_call_id=tool_call_id[:120],
            turn_id=turn_id,
            arguments_json="{}",
            arguments_hash="0" * 64,
            status="rejected",
            confirmation_status="not_required",
            error_message="Agent does not exist, is inactive, or has tools disabled.",
            completed_at=utc_now(),
        )
        db.add(exec_row)
        db.commit()
        db.refresh(exec_row)
        return ToolExecutionOutcome(
            execution=exec_row,
            status="rejected",
            sanitized_result=None,
            error_message=exec_row.error_message,
            confirmation_required=False,
            confirmation_summary=None,
            validation_seconds=0.0,
            auth_check_seconds=auth_s,
            execution_seconds=0.0,
            result_processing_seconds=0.0,
        )

    tool = db.scalar(
        select(Tool)
        .join(AgentTool, AgentTool.tool_id == Tool.id)
        .where(
            AgentTool.agent_id == agent.id,
            Tool.owner_id == owner_id,
            Tool.name == tool_name,
            Tool.is_active.is_(True),
        )
    )
    auth_s = round(time.perf_counter() - t_auth0, 4)

    if tool is None:
        exec_row = ToolExecution(
            owner_id=owner_id,
            agent_id=agent.id,
            session_id=session_id,
            tool_id=None,
            tool_name=tool_name[:64],
            tool_call_id=tool_call_id[:120],
            turn_id=turn_id,
            arguments_json="{}",
            arguments_hash="0" * 64,
            status="rejected",
            confirmation_status="not_required",
            error_message=f"Tool '{tool_name}' is not authorized or active on this agent.",
            completed_at=utc_now(),
        )
        db.add(exec_row)
        db.commit()
        db.refresh(exec_row)
        return ToolExecutionOutcome(
            execution=exec_row,
            status="rejected",
            sanitized_result=None,
            error_message=exec_row.error_message,
            confirmation_required=False,
            confirmation_summary=None,
            validation_seconds=0.0,
            auth_check_seconds=auth_s,
            execution_seconds=0.0,
            result_processing_seconds=0.0,
        )

    # Disallow side-effecting calls when agent policy restricts to read_only_only.
    if tool_execution_policy == "read_only_only" and (
        tool.risk_classification != "read_only" or tool.requires_confirmation
    ):
        exec_row = ToolExecution(
            owner_id=owner_id,
            agent_id=agent.id,
            session_id=session_id,
            tool_id=tool.id,
            tool_name=tool.name,
            tool_call_id=tool_call_id[:120],
            turn_id=turn_id,
            arguments_json="{}",
            arguments_hash="0" * 64,
            status="rejected",
            confirmation_status="not_required",
            error_message=f"Tool '{tool.name}' blocked by read_only_only agent execution policy.",
            completed_at=utc_now(),
        )
        db.add(exec_row)
        db.commit()
        db.refresh(exec_row)
        return ToolExecutionOutcome(
            execution=exec_row,
            status="rejected",
            sanitized_result=None,
            error_message=exec_row.error_message,
            confirmation_required=False,
            confirmation_summary=None,
            validation_seconds=0.0,
            auth_check_seconds=auth_s,
            execution_seconds=0.0,
            result_processing_seconds=0.0,
        )

    t_val0 = time.perf_counter()
    schema = json.loads(tool.parameters_schema_json)
    try:
        validated_args, args_hash = validate_tool_arguments(schema, raw_arguments)
    except ToolValidationError as exc:
        val_s = round(time.perf_counter() - t_val0, 4)
        exec_row = ToolExecution(
            owner_id=owner_id,
            agent_id=agent.id,
            session_id=session_id,
            tool_id=tool.id,
            tool_name=tool.name,
            tool_call_id=tool_call_id[:120],
            turn_id=turn_id,
            arguments_json="{}",
            arguments_hash="0" * 64,
            status="rejected",
            confirmation_status="not_required",
            error_message=_sanitize_tool_error(exc),
            completed_at=utc_now(),
        )
        db.add(exec_row)
        db.commit()
        db.refresh(exec_row)
        return ToolExecutionOutcome(
            execution=exec_row,
            status="rejected",
            sanitized_result=None,
            error_message=exec_row.error_message,
            confirmation_required=False,
            confirmation_summary=None,
            validation_seconds=val_s,
            auth_check_seconds=auth_s,
            execution_seconds=0.0,
            result_processing_seconds=0.0,
        )
    val_s = round(time.perf_counter() - t_val0, 4)
    args_json = json.dumps(validated_args, sort_keys=True, ensure_ascii=False)

    # Check mandatory human confirmation requirement in deterministic backend code.
    if _requires_human_confirmation(tool=tool, tool_execution_policy=tool_execution_policy):
        summary = _format_confirmation_summary(tool, validated_args)
        expires_at = utc_now() + timedelta(
            seconds=max(30, int(settings.TOOLS_CONFIRMATION_EXPIRE_SECONDS))
        )
        exec_row = ToolExecution(
            owner_id=owner_id,
            agent_id=agent.id,
            session_id=session_id,
            tool_id=tool.id,
            tool_name=tool.name,
            tool_call_id=tool_call_id[:120],
            turn_id=turn_id,
            arguments_json=args_json,
            arguments_hash=args_hash,
            status="awaiting_confirmation",
            confirmation_status="pending",
            confirmation_summary=summary,
            confirmation_expires_at=expires_at,
            idempotency_key=f"idem_{uuid4().hex}",
        )
        db.add(exec_row)
        db.commit()
        db.refresh(exec_row)
        return ToolExecutionOutcome(
            execution=exec_row,
            status="awaiting_confirmation",
            sanitized_result=None,
            error_message=None,
            confirmation_required=True,
            confirmation_summary=summary,
            validation_seconds=val_s,
            auth_check_seconds=auth_s,
            execution_seconds=0.0,
            result_processing_seconds=0.0,
        )

    # Approved read-only execution path.
    started_at = utc_now()
    exec_row = ToolExecution(
        owner_id=owner_id,
        agent_id=agent.id,
        session_id=session_id,
        tool_id=tool.id,
        tool_name=tool.name,
        tool_call_id=tool_call_id[:120],
        turn_id=turn_id,
        arguments_json=args_json,
        arguments_hash=args_hash,
        status="executing",
        confirmation_status="not_required",
        started_at=started_at,
    )
    db.add(exec_row)
    db.commit()
    db.refresh(exec_row)

    return execute_persisted_record(
        db=db,
        exec_row=exec_row,
        tool=tool,
        validated_args=validated_args,
        model_manager=model_manager,
        settings=settings,
        validation_seconds=val_s,
        auth_check_seconds=auth_s,
    )


def execute_persisted_record(
    *,
    db: Session,
    exec_row: ToolExecution,
    tool: Tool,
    validated_args: dict[str, Any],
    model_manager: ModelManager,
    settings: Settings,
    validation_seconds: float = 0.0,
    auth_check_seconds: float = 0.0,
) -> ToolExecutionOutcome:
    """Run the underlying builtin/http/webhook backend and persist terminal outcome cleanly."""
    exec_cfg = json.loads(tool.execution_config_json)
    t_exec0 = time.perf_counter()

    try:
        if tool.tool_type == "builtin":
            ctx = BuiltinExecutionContext(
                db=db,
                owner_id=exec_row.owner_id,
                agent_id=exec_row.agent_id,
                model_manager=model_manager,
                settings=settings,
            )
            raw_res = execute_builtin_tool(
                str(exec_cfg["handler_name"]),
                validated_args,
                ctx,
            )
        elif tool.tool_type in ("http", "webhook"):
            raw_res = execute_http_or_webhook_tool(
                db=db,
                owner_id=exec_row.owner_id,
                execution_config=exec_cfg,
                validated_args=validated_args,
                credential_id=tool.credential_id,
                risk_classification=tool.risk_classification,
                timeout_seconds=tool.timeout_seconds,
                idempotency_key=exec_row.idempotency_key,
                settings=settings,
            )
        else:
            raise ToolValidationError(f"Unsupported tool_type '{tool.tool_type}'.")

        exec_s = round(time.perf_counter() - t_exec0, 4)
        t_proc0 = time.perf_counter()
        sanitized_res, res_json = sanitize_tool_output(
            raw_res,
            max_chars=settings.TOOLS_MAX_RESULT_CHARS,
        )
        proc_s = round(time.perf_counter() - t_proc0, 4)

        validate_tool_execution_transition(exec_row.status, "succeeded")
        exec_row.status = "succeeded"
        exec_row.result_json = res_json
        exec_row.error_message = None
        exec_row.execution_duration_seconds = exec_s
        exec_row.completed_at = utc_now()
        exec_row.updated_at = utc_now()
        db.commit()
        db.refresh(exec_row)

        return ToolExecutionOutcome(
            execution=exec_row,
            status="succeeded",
            sanitized_result=sanitized_res,
            error_message=None,
            confirmation_required=False,
            confirmation_summary=exec_row.confirmation_summary,
            validation_seconds=validation_seconds,
            auth_check_seconds=auth_check_seconds,
            execution_seconds=exec_s,
            result_processing_seconds=proc_s,
        )
    except HttpToolUnknownOutcomeError as exc:
        exec_s = round(time.perf_counter() - t_exec0, 4)
        err_msg = _sanitize_tool_error(exc)
        validate_tool_execution_transition(exec_row.status, "unknown_outcome")
        exec_row.status = "unknown_outcome"
        exec_row.error_message = err_msg
        exec_row.execution_duration_seconds = exec_s
        exec_row.completed_at = utc_now()
        exec_row.updated_at = utc_now()
        db.commit()
        db.refresh(exec_row)
        return ToolExecutionOutcome(
            execution=exec_row,
            status="unknown_outcome",
            sanitized_result=None,
            error_message=err_msg,
            confirmation_required=False,
            confirmation_summary=exec_row.confirmation_summary,
            validation_seconds=validation_seconds,
            auth_check_seconds=auth_check_seconds,
            execution_seconds=exec_s,
            result_processing_seconds=0.0,
        )
    except (BuiltinToolError, SSRFSecurityError, HttpToolExecutionError, Exception) as exc:
        exec_s = round(time.perf_counter() - t_exec0, 4)
        err_msg = _sanitize_tool_error(exc)
        logger.warning("Tool '%s' failed (%s).", tool.name, type(exc).__name__)
        validate_tool_execution_transition(exec_row.status, "failed")
        exec_row.status = "failed"
        exec_row.error_message = err_msg
        exec_row.execution_duration_seconds = exec_s
        exec_row.completed_at = utc_now()
        exec_row.updated_at = utc_now()
        db.commit()
        db.refresh(exec_row)
        return ToolExecutionOutcome(
            execution=exec_row,
            status="failed",
            sanitized_result=None,
            error_message=err_msg,
            confirmation_required=False,
            confirmation_summary=exec_row.confirmation_summary,
            validation_seconds=validation_seconds,
            auth_check_seconds=auth_check_seconds,
            execution_seconds=exec_s,
            result_processing_seconds=0.0,
        )
