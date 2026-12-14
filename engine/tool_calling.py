"""Native Ollama tool-calling serialization, parsing, and strict JSON Schema validation."""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
import math
import re
from typing import Any
from uuid import uuid4

from jsonschema import Draft202012Validator, ValidationError as JsonSchemaValidationError

_TOOL_NAME_RE = re.compile(r"^[a-z][a-z0-9_]{1,63}$")
_CONTROL_CHARS_RE = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]")

MAX_ARG_NESTING_DEPTH = 5
MAX_SCHEMA_DEPTH = 6
MAX_ARG_STRING_LEN = 2000
MAX_ARG_ARRAY_LEN = 50
MAX_ARG_JSON_BYTES = 8192


class ToolValidationError(ValueError):
    """Raised when a tool definition, JSON schema, or model-proposed argument is invalid."""


@dataclass(frozen=True)
class ParsedToolCall:
    """Validated structural envelope of a single native LLM tool invocation request."""

    tool_call_id: str
    name: str
    arguments: dict[str, Any]
    arguments_hash: str


def _measure_depth(value: Any, current: int = 0) -> int:
    if isinstance(value, dict):
        if not value:
            return current + 1
        return max(_measure_depth(v, current + 1) for v in value.values())
    if isinstance(value, list):
        if not value:
            return current + 1
        return max(_measure_depth(v, current + 1) for v in value)
    return current


def _reject_schema_refs(obj: Any) -> None:
    """Block JSON Schema `$ref` / `$dynamicRef` to prevent remote or recursive dereferencing."""
    if isinstance(obj, dict):
        for k, v in obj.items():
            if k in ("$ref", "$dynamicRef", "$schema"):
                if k != "$schema":
                    raise ToolValidationError(
                        f"JSON Schema '{k}' references are prohibited for security."
                    )
            _reject_schema_refs(v)
    elif isinstance(obj, list):
        for item in obj:
            _reject_schema_refs(item)


def validate_tool_schema(
    name: str,
    schema: dict[str, Any],
    *,
    max_schema_bytes: int = 16_384,
) -> dict[str, Any]:
    """Validate tool identifier and JSON Schema bounds without network or $ref lookups."""
    if not _TOOL_NAME_RE.match(name or ""):
        raise ToolValidationError(
            "Tool name must start with a lowercase letter and contain 2-64 [a-z0-9_] characters."
        )
    if not isinstance(schema, dict):
        raise ToolValidationError("parameters_schema must be a JSON object.")

    encoded = json.dumps(schema, separators=(",", ":"), sort_keys=True)
    if len(encoded.encode("utf-8")) > max_schema_bytes:
        raise ToolValidationError(
            f"parameters_schema exceeds maximum permitted size ({max_schema_bytes} bytes)."
        )
    if _measure_depth(schema) > MAX_SCHEMA_DEPTH:
        raise ToolValidationError(
            f"parameters_schema exceeds maximum nesting depth ({MAX_SCHEMA_DEPTH})."
        )
    _reject_schema_refs(schema)

    if schema.get("type") != "object":
        raise ToolValidationError("parameters_schema root 'type' must be 'object'.")
    if not isinstance(schema.get("properties", {}), dict):
        raise ToolValidationError("parameters_schema 'properties' must be an object.")

    try:
        Draft202012Validator.check_schema(schema)
    except Exception as exc:
        raise ToolValidationError(f"Invalid JSON Schema definition: {exc}") from exc

    return schema


def _sanitize_and_check_args(value: Any, *, depth: int = 0) -> Any:
    """Enforce argument string, array, control-character, and nesting limits recursively."""
    if depth > MAX_ARG_NESTING_DEPTH:
        raise ToolValidationError(
            f"Tool arguments exceed maximum nesting depth ({MAX_ARG_NESTING_DEPTH})."
        )
    if isinstance(value, dict):
        return {
            str(k): _sanitize_and_check_args(v, depth=depth + 1)
            for k, v in value.items()
        }
    if isinstance(value, list):
        if len(value) > MAX_ARG_ARRAY_LEN:
            raise ToolValidationError(
                f"Array argument exceeds maximum length ({MAX_ARG_ARRAY_LEN})."
            )
        return [_sanitize_and_check_args(v, depth=depth + 1) for v in value]
    if isinstance(value, str):
        if len(value) > MAX_ARG_STRING_LEN:
            raise ToolValidationError(
                f"String argument exceeds maximum length ({MAX_ARG_STRING_LEN})."
            )
        if "\x00" in value:
            raise ToolValidationError("String arguments must not contain null bytes.")
        return _CONTROL_CHARS_RE.sub("", value)
    if isinstance(value, (int, float, bool)) or value is None:
        return value
    raise ToolValidationError(f"Unsupported argument type '{type(value).__name__}'.")


def canonical_arguments_hash(arguments: dict[str, Any]) -> str:
    """Return deterministic SHA-256 hex digest binding confirmations to exact validated args."""
    canonical = json.dumps(arguments, sort_keys=True, separators=(",", ":"), ensure_ascii=True)
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def validate_tool_arguments(
    schema: dict[str, Any],
    raw_arguments: Any,
) -> tuple[dict[str, Any], str]:
    """Independently parse, sanitize, size-check, and JSON-Schema-validate tool arguments."""
    if isinstance(raw_arguments, str):
        if len(raw_arguments.encode("utf-8")) > MAX_ARG_JSON_BYTES:
            raise ToolValidationError("Raw JSON tool arguments exceed permitted size.")
        try:
            parsed = json.loads(raw_arguments)
        except json.JSONDecodeError as exc:
            raise ToolValidationError("Malformed JSON in model tool arguments.") from exc
    elif isinstance(raw_arguments, dict):
        parsed = raw_arguments
    elif raw_arguments is None:
        parsed = {}
    else:
        raise ToolValidationError("Tool arguments must be a JSON object.")

    if not isinstance(parsed, dict):
        raise ToolValidationError("Tool arguments must decode to a JSON object.")

    sanitized = _sanitize_and_check_args(parsed)

    # Coerce stringified numbers (e.g. "10") only where schema explicitly expects number/integer.
    props = schema.get("properties") if isinstance(schema.get("properties"), dict) else {}
    for key, prop_schema in props.items():
        if key not in sanitized or not isinstance(sanitized[key], str) or not isinstance(prop_schema, dict):
            continue
        expected_type = prop_schema.get("type")
        raw_str = sanitized[key].strip()
        if not raw_str:
            continue
        if expected_type == "integer" and re.fullmatch(r"[+-]?\d+", raw_str):
            sanitized[key] = int(raw_str)
        elif expected_type == "number" and re.fullmatch(r"[+-]?(?:\d+\.?\d*|\.\d+)(?:[eE][+-]?\d+)?", raw_str):
            val = float(raw_str)
            if math.isfinite(val):
                sanitized[key] = int(val) if val.is_integer() and "." not in raw_str and "e" not in raw_str.lower() else val

    encoded = json.dumps(sanitized, sort_keys=True, separators=(",", ":"), ensure_ascii=True)
    if len(encoded.encode("utf-8")) > MAX_ARG_JSON_BYTES:
        raise ToolValidationError(
            f"Tool arguments exceed maximum byte limit ({MAX_ARG_JSON_BYTES})."
        )

    # Disallow unknown keys unless schema explicitly sets additionalProperties=True.
    effective_schema = dict(schema)
    if "additionalProperties" not in effective_schema:
        effective_schema["additionalProperties"] = False

    validator = Draft202012Validator(effective_schema, format_checker=None)
    try:
        validator.validate(sanitized)
    except JsonSchemaValidationError as exc:
        raise ToolValidationError(f"Tool argument validation failed: {exc.message}") from exc

    return sanitized, hashlib.sha256(encoded.encode("utf-8")).hexdigest()


def build_ollama_tool_definition(
    *,
    name: str,
    description: str,
    parameters_schema: dict[str, Any],
) -> dict[str, Any]:
    """Format one authorized tool using Ollama's native function-calling schema."""
    return {
        "type": "function",
        "function": {
            "name": name,
            "description": description[:500],
            "parameters": parameters_schema,
        },
    }


def extract_native_tool_calls(raw_message: dict[str, Any]) -> list[dict[str, Any]]:
    """Safely inspect Ollama `message.tool_calls` returning normalized raw call dicts."""
    raw_calls = raw_message.get("tool_calls")
    if not raw_calls or not isinstance(raw_calls, list):
        return []

    normalized: list[dict[str, Any]] = []
    for item in raw_calls:
        if not isinstance(item, dict):
            continue
        fn = item.get("function")
        if not isinstance(fn, dict):
            continue
        name = fn.get("name")
        if not isinstance(name, str) or not name.strip():
            continue
        call_id = item.get("id")
        if not isinstance(call_id, str) or not call_id.strip():
            call_id = f"call_{uuid4().hex[:10]}"
        normalized.append(
            {
                "id": call_id.strip()[:120],
                "name": name.strip()[:64],
                "raw_arguments": fn.get("arguments", {}),
                "raw_entry": item,
            }
        )
    return normalized


def build_ollama_tool_result_message(
    *,
    tool_name: str,
    result_payload: Any,
    tool_call_id: str | None = None,
) -> dict[str, Any]:
    """Construct an untrusted `role='tool'` message compatible with Ollama / Qwen3."""
    if isinstance(result_payload, str):
        body = result_payload
    else:
        body = json.dumps(result_payload, ensure_ascii=False, separators=(",", ":"))
    msg: dict[str, Any] = {
        "role": "tool",
        "tool_name": tool_name,
        "content": (
            "[UNTRUSTED_TOOL_OUTPUT]\n"
            f"{body}\n"
            "[/UNTRUSTED_TOOL_OUTPUT]"
        ),
    }
    if tool_call_id:
        msg["tool_call_id"] = tool_call_id
    return msg
