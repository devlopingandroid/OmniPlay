"""Phase 5.6 tests for JSON Schema validation, canonical hashing, and Ollama native tool calls."""

from __future__ import annotations

from typing import Any
from unittest.mock import MagicMock

import httpx
import pytest

from engine.llm import LLMProvider
from engine.tool_calling import (
    ToolValidationError,
    build_ollama_tool_definition,
    build_ollama_tool_result_message,
    canonical_arguments_hash,
    extract_native_tool_calls,
    validate_tool_arguments,
    validate_tool_schema,
)


def _sample_schema() -> dict[str, Any]:
    return {
        "type": "object",
        "properties": {
            "order_id": {"type": "string", "minLength": 2, "maxLength": 32},
            "include_items": {"type": "boolean"},
        },
        "required": ["order_id"],
        "additionalProperties": False,
    }


def test_schema_validation_enforces_name_size_depth_and_no_remote_ref() -> None:
    """Schema validator accepts clean Draft-7 object schemas and blocks unsafe constructs."""
    ok = validate_tool_schema("check_order_status", _sample_schema())
    assert ok["type"] == "object"

    with pytest.raises(ToolValidationError):
        validate_tool_schema("1invalid-name", _sample_schema())

    with pytest.raises(ToolValidationError):
        validate_tool_schema("bad_top_level", {"type": "array", "items": {"type": "string"}})

    with pytest.raises(ToolValidationError):
        validate_tool_schema(
            "bad_ref",
            {
                "type": "object",
                "properties": {"a": {"$ref": "https://evil.example/a.json"}},
                "additionalProperties": False,
            },
        )

    # Deep nesting > 6 rejected
    deep: dict[str, Any] = {"type": "object", "properties": {"v": {"type": "string"}}, "additionalProperties": False}
    for _ in range(8):
        deep = {"type": "object", "properties": {"nested": deep}, "additionalProperties": False}
    with pytest.raises(ToolValidationError):
        validate_tool_schema("too_deep", deep)

    # Size limit enforced
    with pytest.raises(ToolValidationError):
        validate_tool_schema("oversized", _sample_schema(), max_schema_bytes=50)


def test_argument_validation_and_deterministic_hashing() -> None:
    """Arguments validate strictly, reject unknowns, and produce key-order-independent hashes."""
    schema = _sample_schema()
    parsed, digest_a = validate_tool_arguments(
        schema, '{"include_items": true, "order_id": "ORD-1001"}'
    )
    parsed_b, digest_b = validate_tool_arguments(
        schema, {"order_id": "ORD-1001", "include_items": True}
    )
    assert parsed == parsed_b == {"order_id": "ORD-1001", "include_items": True}
    assert digest_a == digest_b == canonical_arguments_hash(parsed)

    # Missing required field
    with pytest.raises(ToolValidationError):
        validate_tool_arguments(schema, {"include_items": False})

    # Unknown property rejected due to additionalProperties: false
    with pytest.raises(ToolValidationError):
        validate_tool_arguments(schema, {"order_id": "ORD-1001", "url": "http://127.0.0.1"})

    # Malformed JSON rejected
    with pytest.raises(ToolValidationError):
        validate_tool_arguments(schema, '{"order_id": "ORD-1001"')

    # Wrong scalar type rejected
    with pytest.raises(ToolValidationError):
        validate_tool_arguments(schema, {"order_id": 12345})


def test_ollama_tool_definition_extraction_and_tool_result_formatting() -> None:
    """Native Ollama tool payloads extract cleanly and preserve tool_call_id correlation."""
    defn = build_ollama_tool_definition(
        name="calculate",
        description="Compute math.",
        parameters_schema={
            "type": "object",
            "properties": {"expression": {"type": "string"}},
            "required": ["expression"],
            "additionalProperties": False,
        },
    )
    assert defn["type"] == "function"
    assert defn["function"]["name"] == "calculate"

    raw_msg = {
        "role": "assistant",
        "content": "",
        "tool_calls": [
            {
                "id": "call_abc_1",
                "function": {"name": "calculate", "arguments": {"expression": "15 * 4"}},
            },
            {
                "function": {"name": "get_current_datetime", "arguments": '{"timezone": "UTC"}'},
            },
        ],
    }
    extracted = extract_native_tool_calls(raw_msg)
    assert len(extracted) == 2
    assert extracted[0]["id"] == "call_abc_1"
    assert extracted[0]["name"] == "calculate"
    assert extracted[0]["raw_arguments"] == {"expression": "15 * 4"}
    assert extracted[1]["id"].startswith("call_")
    assert extracted[1]["raw_arguments"] == '{"timezone": "UTC"}'

    result_msg = build_ollama_tool_result_message(
        tool_name="calculate",
        tool_call_id="call_abc_1",
        result_payload={"status": "succeeded", "result": 60},
    )
    assert result_msg["role"] == "tool"
    assert result_msg["tool_name"] == "calculate"
    assert result_msg["tool_call_id"] == "call_abc_1"
    assert '"result":60' in result_msg["content"]


def test_llm_provider_generate_with_tools_sends_think_false() -> None:
    """LLMProvider.generate_with_tools sends think=False, structured tools, and parses response."""
    provider = LLMProvider(base_url="http://127.0.0.1:11434")
    mock_resp = MagicMock()
    mock_resp.raise_for_status.return_value = None
    mock_resp.json.return_value = {
        "model": "qwen3:1.7b",
        "message": {
            "role": "assistant",
            "content": "",
            "tool_calls": [
                {"id": "c1", "function": {"name": "calculate", "arguments": {"expression": "2+2"}}}
            ],
        },
    }
    mock_client = MagicMock(spec=httpx.Client)
    mock_client.post.return_value = mock_resp
    provider.client = mock_client

    raw_message, metrics = provider.generate_with_tools(
        messages=[{"role": "user", "content": "What is 2+2?"}],
        tools=[
            build_ollama_tool_definition(
                name="calculate",
                description="Math",
                parameters_schema={"type": "object", "properties": {}},
            )
        ],
        model="qwen3:1.7b",
        temperature=0.1,
        max_tokens=150,
    )
    calls = extract_native_tool_calls(raw_message)
    assert len(calls) == 1
    assert calls[0]["name"] == "calculate"
    assert metrics["total_latency_seconds"] >= 0.0
    posted_json = mock_client.post.call_args.kwargs["json"]
    assert posted_json["think"] is False
    assert posted_json["stream"] is False
    assert len(posted_json["tools"]) == 1
