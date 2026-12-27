"""Approved built-in Python tool implementations (no eval, exec, shell, or arbitrary I/O)."""

from __future__ import annotations

import ast
from collections.abc import Callable
from dataclasses import dataclass
from datetime import datetime
import math
import operator
from typing import Any
from uuid import UUID
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

from backend.core.config import Settings
from backend.services.model_manager import ModelManager
from backend.services.retrieval_service import retrieve_for_agent_sync


class BuiltinToolError(ValueError):
    """Raised when a built-in tool fails safely on invalid domain input."""


@dataclass(frozen=True)
class BuiltinExecutionContext:
    """Authorized runtime context bound to a single turn's authenticated owner and agent."""

    db: Any
    owner_id: UUID
    agent_id: UUID
    model_manager: ModelManager
    settings: Settings


@dataclass(frozen=True)
class BuiltinToolSpec:
    """Immutable descriptor pairing an approved Python function with its JSON Schema."""

    handler_name: str
    default_name: str
    display_name: str
    description: str
    risk_classification: str
    requires_confirmation: bool
    parameters_schema: dict[str, Any]
    fn: Callable[[dict[str, Any], BuiltinExecutionContext], dict[str, Any]]
    is_synthetic_demo: bool = False


_BIN_OPS = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.FloorDiv: operator.floordiv,
    ast.Mod: operator.mod,
    ast.Pow: operator.pow,
}
_UNARY_OPS = {
    ast.UAdd: operator.pos,
    ast.USub: operator.neg,
}
_MAX_CALC_AST_NODES = 32


def _eval_math_ast(node: ast.AST, counter: list[int]) -> float:
    counter[0] += 1
    if counter[0] > _MAX_CALC_AST_NODES:
        raise BuiltinToolError("Arithmetic expression is too complex.")

    if isinstance(node, ast.Expression):
        return _eval_math_ast(node.body, counter)
    if isinstance(node, ast.Constant):
        if isinstance(node.value, bool) or not isinstance(node.value, (int, float)):
            raise BuiltinToolError("Only numeric literals are allowed in arithmetic expressions.")
        val = float(node.value)
        if not math.isfinite(val) or abs(val) > 1e12:
            raise BuiltinToolError("Numeric operand exceeds allowed magnitude.")
        return val
    if isinstance(node, ast.UnaryOp) and type(node.op) in _UNARY_OPS:
        return float(_UNARY_OPS[type(node.op)](_eval_math_ast(node.operand, counter)))
    if isinstance(node, ast.BinOp) and type(node.op) in _BIN_OPS:
        left = _eval_math_ast(node.left, counter)
        right = _eval_math_ast(node.right, counter)
        if isinstance(node.op, (ast.Div, ast.FloorDiv, ast.Mod)) and right == 0:
            raise BuiltinToolError("Division or modulo by zero is not permitted.")
        if isinstance(node.op, ast.Pow):
            if abs(right) > 100 or abs(left) > 1e4:
                raise BuiltinToolError("Exponent or base exceeds safe calculation bounds.")
        res = float(_BIN_OPS[type(node.op)](left, right))
        if not math.isfinite(res) or abs(res) > 1e15:
            raise BuiltinToolError("Calculated result overflowed safe bounds.")
        return res
    raise BuiltinToolError("Unsupported arithmetic syntax or operator.")


def _handle_get_current_datetime(
    args: dict[str, Any],
    _ctx: BuiltinExecutionContext,
) -> dict[str, Any]:
    tz_name = str(args.get("timezone") or "UTC").strip()
    try:
        tz = ZoneInfo(tz_name)
    except ZoneInfoNotFoundError as exc:
        raise BuiltinToolError(f"Unknown IANA timezone '{tz_name}'.") from exc
    now = datetime.now(tz)
    return {
        "timezone": tz_name,
        "iso_datetime": now.isoformat(),
        "date": now.strftime("%Y-%m-%d"),
        "time_24h": now.strftime("%H:%M:%S"),
        "weekday": now.strftime("%A"),
    }


def _handle_calculate(
    args: dict[str, Any],
    _ctx: BuiltinExecutionContext,
) -> dict[str, Any]:
    expr = str(args["expression"]).strip()
    if not expr or len(expr) > 120:
        raise BuiltinToolError("Expression must be 1-120 characters.")
    try:
        tree = ast.parse(expr, mode="eval")
    except SyntaxError as exc:
        raise BuiltinToolError("Malformed arithmetic expression.") from exc

    value = _eval_math_ast(tree, [0])
    # Format integer values cleanly when exact.
    formatted: int | float = int(value) if value.is_integer() else round(value, 6)
    return {"expression": expr, "result": formatted}


_LENGTH_IN_METERS = {
    "mm": 0.001,
    "cm": 0.01,
    "m": 1.0,
    "km": 1000.0,
    "in": 0.0254,
    "ft": 0.3048,
    "mi": 1609.344,
}
_MASS_IN_KG = {
    "g": 0.001,
    "kg": 1.0,
    "oz": 0.028349523125,
    "lb": 0.45359237,
}


_UNIT_ALIASES: dict[str, str] = {
    "millimeter": "mm",
    "millimeters": "mm",
    "millimetre": "mm",
    "millimetres": "mm",
    "centimeter": "cm",
    "centimeters": "cm",
    "centimetre": "cm",
    "centimetres": "cm",
    "meter": "m",
    "meters": "m",
    "metre": "m",
    "metres": "m",
    "kilometer": "km",
    "kilometers": "km",
    "kilometre": "km",
    "kilometres": "km",
    "inch": "in",
    "inches": "in",
    "foot": "ft",
    "feet": "ft",
    "mile": "mi",
    "miles": "mi",
    "gram": "g",
    "grams": "g",
    "kilogram": "kg",
    "kilograms": "kg",
    "ounce": "oz",
    "ounces": "oz",
    "pound": "lb",
    "pounds": "lb",
    "lbs": "lb",
    "celsius": "c",
    "centigrade": "c",
    "degree celsius": "c",
    "degrees celsius": "c",
    "degc": "c",
    "°c": "c",
    "fahrenheit": "f",
    "degree fahrenheit": "f",
    "degrees fahrenheit": "f",
    "degf": "f",
    "°f": "f",
    "kelvin": "k",
    "degree kelvin": "k",
    "degrees kelvin": "k",
    "degk": "k",
}


def _normalize_unit(unit_raw: str) -> str:
    cleaned = str(unit_raw).strip().lower().rstrip(".")
    return _UNIT_ALIASES.get(cleaned, cleaned)


def _handle_convert_units(
    args: dict[str, Any],
    _ctx: BuiltinExecutionContext,
) -> dict[str, Any]:
    raw_val = float(args["value"])
    if not math.isfinite(raw_val) or abs(raw_val) > 1e12:
        raise BuiltinToolError("Numeric value out of bounds for conversion.")
    src = _normalize_unit(args["from_unit"])
    dst = _normalize_unit(args["to_unit"])

    if src in _LENGTH_IN_METERS and dst in _LENGTH_IN_METERS:
        converted = raw_val * _LENGTH_IN_METERS[src] / _LENGTH_IN_METERS[dst]
        return {"value": raw_val, "from_unit": src, "to_unit": dst, "result": round(converted, 6)}
    if src in _MASS_IN_KG and dst in _MASS_IN_KG:
        converted = raw_val * _MASS_IN_KG[src] / _MASS_IN_KG[dst]
        return {"value": raw_val, "from_unit": src, "to_unit": dst, "result": round(converted, 6)}
    temp_units = {"c", "f", "k"}
    if src in temp_units and dst in temp_units:
        if src == "c":
            c_val = raw_val
        elif src == "f":
            c_val = (raw_val - 32.0) * 5.0 / 9.0
        else:
            c_val = raw_val - 273.15
        if dst == "c":
            out = c_val
        elif dst == "f":
            out = c_val * 9.0 / 5.0 + 32.0
        else:
            out = c_val + 273.15
        return {"value": raw_val, "from_unit": src, "to_unit": dst, "result": round(out, 4)}

    raise BuiltinToolError(
        f"Unsupported conversion from '{src}' to '{dst}'."
    )


def _handle_search_knowledge_base(
    args: dict[str, Any],
    ctx: BuiltinExecutionContext,
) -> dict[str, Any]:
    query = str(args["query"]).strip()
    top_k = int(args.get("top_k") or ctx.settings.RETRIEVAL_TOP_K_DEFAULT)
    res = retrieve_for_agent_sync(
        ctx.db,
        owner_id=ctx.owner_id,
        agent_id=ctx.agent_id,
        query=query,
        model_manager=ctx.model_manager,
        settings=ctx.settings,
        top_k=min(max(1, top_k), ctx.settings.RETRIEVAL_TOP_K_MAX),
        require_active_agent=True,
    )
    return {
        "query": res.query,
        "match_count": len(res.chunks),
        "matches": [
            {
                "document_name": c.document_name,
                "page_start": c.page_start,
                "page_end": c.page_end,
                "similarity_score": c.similarity_score,
                "text": c.text[:500],
            }
            for c in res.chunks
        ],
    }


def _handle_demo_check_appointment_slots(
    args: dict[str, Any],
    _ctx: BuiltinExecutionContext,
) -> dict[str, Any]:
    date_str = str(args["date"]).strip()
    service = str(args.get("service_type") or "support").strip().lower()
    if len(date_str) != 10 or date_str[4] != "-" or date_str[7] != "-":
        raise BuiltinToolError("Date must follow YYYY-MM-DD format.")
    try:
        parsed_date = datetime.strptime(date_str, "%Y-%m-%d")
    except ValueError as exc:
        raise BuiltinToolError("Invalid calendar date supplied.") from exc

    # Weekend closure matches Northstar Robotics synthetic Mon-Fri support hours demo.
    if parsed_date.weekday() >= 5:
        slots: list[str] = []
    elif service == "onboarding":
        slots = ["11:00", "15:30"]
    else:
        slots = ["10:30", "14:00", "16:30"]

    return {
        "synthetic_demo": True,
        "note": "Synthetic demonstration schedule only; not connected to a real booking calendar.",
        "date": date_str,
        "service_type": service,
        "available_slots_local": slots,
    }


BUILTIN_TOOL_REGISTRY: dict[str, BuiltinToolSpec] = {
    "get_current_datetime": BuiltinToolSpec(
        handler_name="get_current_datetime",
        default_name="get_current_datetime",
        display_name="Current Date & Time",
        description="Get current date and time for a validated IANA timezone (e.g. UTC, Asia/Kolkata).",
        risk_classification="read_only",
        requires_confirmation=False,
        parameters_schema={
            "type": "object",
            "properties": {
                "timezone": {
                    "type": "string",
                    "minLength": 1,
                    "maxLength": 64,
                    "default": "UTC",
                    "description": "IANA timezone name such as UTC or Asia/Kolkata.",
                }
            },
            "required": [],
            "additionalProperties": False,
        },
        fn=_handle_get_current_datetime,
    ),
    "calculate": BuiltinToolSpec(
        handler_name="calculate",
        default_name="calculate",
        display_name="Safe Arithmetic Calculator",
        description="Evaluate numeric arithmetic expressions (+, -, *, /, //, %, **) safely.",
        risk_classification="read_only",
        requires_confirmation=False,
        parameters_schema={
            "type": "object",
            "properties": {
                "expression": {
                    "type": "string",
                    "minLength": 1,
                    "maxLength": 120,
                    "description": "Arithmetic expression using numbers and operators.",
                }
            },
            "required": ["expression"],
            "additionalProperties": False,
        },
        fn=_handle_calculate,
    ),
    "convert_units": BuiltinToolSpec(
        handler_name="convert_units",
        default_name="convert_units",
        display_name="Unit Converter",
        description="Convert length (mm, cm, m, km, in, ft, mi), mass (g, kg, oz, lb), or temperature (c, f, k).",
        risk_classification="read_only",
        requires_confirmation=False,
        parameters_schema={
            "type": "object",
            "properties": {
                "value": {
                    "type": "number",
                    "description": "Numeric quantity to convert (for example 10 or 25.5).",
                },
                "from_unit": {
                    "type": "string",
                    "minLength": 1,
                    "maxLength": 24,
                    "description": "Source unit code such as mi, km, m, cm, mm, ft, in, kg, g, lb, oz, c, f, or k.",
                },
                "to_unit": {
                    "type": "string",
                    "minLength": 1,
                    "maxLength": 24,
                    "description": "Target unit code such as km, mi, m, cm, mm, ft, in, kg, g, lb, oz, c, f, or k.",
                },
            },
            "required": ["value", "from_unit", "to_unit"],
            "additionalProperties": False,
        },
        fn=_handle_convert_units,
    ),
    "search_knowledge_base": BuiltinToolSpec(
        handler_name="search_knowledge_base",
        default_name="search_knowledge_base",
        display_name="Search Attached Knowledge Base",
        description="Search the agent's currently attached authorized knowledge bases for factual passages.",
        risk_classification="read_only",
        requires_confirmation=False,
        parameters_schema={
            "type": "object",
            "properties": {
                "query": {
                    "type": "string",
                    "minLength": 1,
                    "maxLength": 400,
                    "description": "Concise search query matching what the user asked about.",
                },
                "top_k": {"type": "integer", "minimum": 1, "maximum": 5, "default": 3},
            },
            "required": ["query"],
            "additionalProperties": False,
        },
        fn=_handle_search_knowledge_base,
    ),
    "demo_check_appointment_slots": BuiltinToolSpec(
        handler_name="demo_check_appointment_slots",
        default_name="demo_check_appointment_slots",
        display_name="Demo Appointment Availability Check",
        description="Check synthetic demonstration appointment slots for an explicit YYYY-MM-DD date provided by the user.",
        risk_classification="read_only",
        requires_confirmation=False,
        is_synthetic_demo=True,
        parameters_schema={
            "type": "object",
            "properties": {
                "date": {
                    "type": "string",
                    "minLength": 10,
                    "maxLength": 10,
                    "description": "Appointment date in YYYY-MM-DD format specified by the user (or resolved from today/tomorrow). Never invent default past dates.",
                },
                "service_type": {
                    "type": "string",
                    "minLength": 1,
                    "maxLength": 32,
                    "default": "support",
                    "description": "Optional service category ('support' or 'onboarding').",
                },
            },
            "required": ["date"],
            "additionalProperties": False,
        },
        fn=_handle_demo_check_appointment_slots,
    ),
}


def get_builtin_tool_spec(handler_name: str) -> BuiltinToolSpec | None:
    """Return approved BuiltinToolSpec if registered cleanly."""
    return BUILTIN_TOOL_REGISTRY.get((handler_name or "").strip())


def execute_builtin_tool(
    handler_name: str,
    validated_args: dict[str, Any],
    ctx: BuiltinExecutionContext,
) -> dict[str, Any]:
    """Execute one approved built-in handler strictly against validated arguments."""
    spec = get_builtin_tool_spec(handler_name)
    if spec is None:
        raise BuiltinToolError(f"Unregistered built-in tool handler '{handler_name}'.")
    return spec.fn(validated_args, ctx)
