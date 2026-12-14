"""Regression tests for Phase 5.8 accuracy, performance, security, and telemetry hardening."""

from __future__ import annotations

import json
from types import SimpleNamespace
from uuid import uuid4

import numpy as np
import pytest

from backend.schemas.websocket import ClientControlMessage
from backend.services.http_tool_service import _extract_sanitized_response
from backend.services.retrieval_service import select_relevant_chunks
from backend.services.tool_registry import BuiltinExecutionContext, _handle_convert_units
from backend.services.vector_search_service import VectorCandidate, VectorSearchResult
from engine.stt import STTProvider
from engine.tool_calling import ToolValidationError, validate_tool_arguments
from engine.tts_onnx import _split_tts_sentences


def test_stt_ultra_low_energy_silence_fast_rejected() -> None:
    """Dead ambient microphone silence below noise floor fast-rejects without model inference."""
    calls: list[int] = []
    stt = STTProvider.__new__(STTProvider)
    stt.model_size = "base.en"
    stt.default_language = "en"
    stt.beam_size = 1

    class _NeverCalledModel:
        def transcribe(self, *_args, **_kwargs):
            calls.append(1)
            return iter([]), SimpleNamespace(duration=1.0, language="en")

    stt.model = _NeverCalledModel()
    quiet_room = np.full(16000, 0.00002, dtype=np.float32)
    out = stt.transcribe(quiet_room)
    assert out["text"] == ""
    assert out["rejected_segments"] == 1
    assert out["infer_time_seconds"] == 0.0
    assert calls == []


def test_split_tts_sentences_merges_tiny_segments() -> None:
    """Multi-sentence text splits cleanly for lower TTFA without tiny micro-fragments."""
    assert _split_tts_sentences("Order is ready.") == ["Order is ready."]
    parts = _split_tts_sentences(
        "Hello! Your order NR-1001 is shipped. Delivery takes three business days."
    )
    assert len(parts) == 2
    assert parts[0] == "Hello! Your order NR-1001 is shipped."
    assert parts[1] == "Delivery takes three business days."


def test_tool_schema_numeric_coercion_and_unit_aliases() -> None:
    """Stringified numbers coerce safely for number/integer properties; units normalize cleanly."""
    schema = {
        "type": "object",
        "properties": {
            "value": {"type": "number"},
            "from_unit": {"type": "string", "minLength": 1, "maxLength": 24},
            "to_unit": {"type": "string", "minLength": 1, "maxLength": 24},
        },
        "required": ["value", "from_unit", "to_unit"],
        "additionalProperties": False,
    }
    parsed, _ = validate_tool_arguments(
        schema,
        {"value": "10", "from_unit": "miles", "to_unit": "kilometers"},
    )
    assert parsed["value"] == 10 and isinstance(parsed["value"], int)

    with pytest.raises(ToolValidationError):
        validate_tool_arguments(
            schema,
            {"value": "ten", "from_unit": "miles", "to_unit": "kilometers"},
        )

    dummy_ctx = BuiltinExecutionContext(
        db=None,
        owner_id=uuid4(),
        agent_id=uuid4(),
        model_manager=None,  # type: ignore[arg-type]
        settings=None,  # type: ignore[arg-type]
    )
    res = _handle_convert_units(parsed, dummy_ctx)
    assert res["from_unit"] == "mi"
    assert res["to_unit"] == "km"
    assert res["result"] == pytest.approx(16.09344, abs=1e-4)


def test_retrieval_hybrid_lexical_boost_preserves_cosine_and_threshold() -> None:
    """Hybrid ranking boosts genuine domain lexical overlap while keeping true cosine scores."""
    c_generic = VectorCandidate(
        knowledge_base_id=uuid4(),
        document_id=uuid4(),
        document_name="guide.md",
        chunk_id=uuid4(),
        chunk_index=0,
        page_start=1,
        page_end=1,
        section_heading="Overview",
        text="Northstar Robotics produces autonomous kits in Bengaluru.",
        token_count=20,
        content_hash="h0",
        similarity_score=0.52,
    )
    c_exact = VectorCandidate(
        knowledge_base_id=c_generic.knowledge_base_id,
        document_id=c_generic.document_id,
        document_name="guide.md",
        chunk_id=uuid4(),
        chunk_index=1,
        page_start=2,
        page_end=2,
        section_heading="Returns",
        text="Unopened items require original packaging within 17 calendar days.",
        token_count=20,
        content_hash="h1",
        similarity_score=0.485,
    )
    sr = VectorSearchResult(
        candidates=[c_generic, c_exact],
        filtering_latency_seconds=0.001,
        embedding_latency_seconds=0.01,
        search_latency_seconds=0.001,
        candidate_chunk_count=2,
        cache_hit=False,
    )
    selected = select_relevant_chunks(
        sr,
        top_k=2,
        min_similarity=0.45,
        query="Do I need the original packaging for unopened returns?",
    )
    assert [c.chunk_index for c in selected] == [1, 0]
    assert selected[0].similarity_score == pytest.approx(0.485)

    # Zero-similarity unrelated candidate stays rejected cleanly.
    c_irrel = VectorCandidate(
        knowledge_base_id=c_generic.knowledge_base_id,
        document_id=c_generic.document_id,
        document_name="guide.md",
        chunk_id=uuid4(),
        chunk_index=2,
        page_start=3,
        page_end=3,
        section_heading="Other",
        text="Unrelated penguins sentence.",
        token_count=10,
        content_hash="h2",
        similarity_score=0.10,
    )
    sr_irrel = VectorSearchResult(
        candidates=[c_irrel],
        filtering_latency_seconds=0.0,
        embedding_latency_seconds=0.0,
        search_latency_seconds=0.0,
        candidate_chunk_count=1,
        cache_hit=False,
    )
    assert select_relevant_chunks(sr_irrel, top_k=2, min_similarity=0.45, query="penguins") == []


def test_websocket_playback_done_accepts_optional_turn_id() -> None:
    """ClientControlMessage supports optional turn_id correlation without breaking legacy acks."""
    legacy = ClientControlMessage.model_validate({"type": "playback_done"})
    assert legacy.turn_id is None
    correlated = ClientControlMessage.model_validate(
        {"type": "playback_done", "turn_id": "turn-123"}
    )
    assert correlated.turn_id == "turn-123"


def test_http_response_recursive_redaction_bounds_and_projection() -> None:
    """External tool responses strip nested secrets, bound payloads, and project dot-paths."""
    payload = {
        "order": {"status": "Shipped", "eta": "3 days"},
        "auth": {"access_token": "secret_tok_999", "x-api-key": "k_live"},
        "items": list(range(80)),
        "note": "ok\x00" + ("A" * 2500),
    }
    raw = json.dumps(payload).encode("utf-8")

    full_sanitized = _extract_sanitized_response(
        raw,
        content_type="application/json",
        expected_content_type="application/json",
        response_fields=[],
    )["data"]
    assert "secret_tok_999" not in json.dumps(full_sanitized)
    assert "k_live" not in json.dumps(full_sanitized)
    assert len(full_sanitized["items"]) == 50
    assert "\x00" not in full_sanitized["note"]
    assert full_sanitized["note"].endswith("[truncated]")
    assert len(full_sanitized["note"]) <= 2000

    projected = _extract_sanitized_response(
        raw,
        content_type="application/json",
        expected_content_type="application/json",
        response_fields=["order.status"],
    )["data"]
    assert projected == {"order.status": "Shipped"}
