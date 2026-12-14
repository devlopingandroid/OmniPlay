"""Phase 5.5 tests for REST voice-to-voice RAG headers and real-time WebSocket RAG streaming."""

from __future__ import annotations

import io
from pathlib import Path
import time
import wave

from alembic import command
from alembic.config import Config
from fastapi.testclient import TestClient
import numpy as np
import pytest
from sqlalchemy.orm import sessionmaker

from backend.core.config import Settings, get_settings
from backend.core.database import create_db_engine, get_db
from backend.main import app
from backend.services.audio_buffer import float32_to_pcm16_le
from backend.services.ingestion_manager import IngestionManager
from backend.services.knowledge_cache import reset_shared_knowledge_cache
from backend.services.model_manager import ModelManager, get_model_manager
from backend.services.session_service import SessionLockManager
from backend.services.websocket_manager import WebSocketManager
from tests.conftest import authenticate_client, get_ws_ticket
from tests.test_conversation import MockSTT, MockTTS
from tests.test_vector_search import _TopicSentenceTransformer
from tests.test_websocket import ScriptedVADProvider

PROJECT_ROOT = Path(__file__).resolve().parent.parent
ALEMBIC_INI_PATH = PROJECT_ROOT / "alembic.ini"


class _RAGVoiceMockLLM:
    def __init__(self) -> None:
        self.calls: list[list[dict[str, str]]] = []
        self.health_state = "ready"

    def health(self) -> dict:
        return {"status": self.health_state}

    def generate_stateless(self, **kwargs):
        msgs = kwargs.get("messages") or []
        self.calls.append(list(msgs))
        joined = "\n".join(m["content"] for m in msgs)
        reply = (
            "The refund window is 17 days."
            if "17 days" in joined
            else "I couldn't find that information in the available knowledge base."
        )
        return reply, {"ttft_seconds": 0.01, "total_latency_seconds": 0.02}

    def stream_stateless(self, **kwargs):
        reply, metrics = self.generate_stateless(**kwargs)
        yield {"type": "token", "content": reply}
        yield {
            "type": "done",
            "content": reply,
            "model": kwargs.get("model", "qwen3:1.7b"),
            "metrics": metrics,
        }


def _make_wav_bytes(duration_sec: float = 0.25, sample_rate: int = 16000) -> bytes:
    samples = int(duration_sec * sample_rate)
    pcm16 = (np.zeros(samples, dtype=np.float32) * 32767).astype("<i2").tobytes()
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        wf.writeframes(pcm16)
    return buf.getvalue()


@pytest.fixture()
def rag_voice_env(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    import sentence_transformers

    monkeypatch.setattr(
        sentence_transformers,
        "SentenceTransformer",
        lambda mid, **kw: _TopicSentenceTransformer(mid, **kw),
    )
    reset_shared_knowledge_cache()

    db_file = tmp_path / "rag_voice.db"
    database_url = f"sqlite:///{db_file}"
    storage_dir = tmp_path / "kb_storage"

    cfg = Config(str(ALEMBIC_INI_PATH))
    cfg.set_main_option("sqlalchemy.url", database_url)
    command.upgrade(cfg, "head")

    engine = create_db_engine(database_url)
    SessionLocal = sessionmaker(bind=engine, autocommit=False, autoflush=False, expire_on_commit=False)
    settings = Settings(
        DATABASE_URL=database_url,
        KNOWLEDGE_STORAGE_DIR=str(storage_dir),
        KNOWLEDGE_AUTO_PROCESS_ON_UPLOAD=True,
        KNOWLEDGE_CHUNK_TARGET_TOKENS=40,
        KNOWLEDGE_CHUNK_OVERLAP_TOKENS=8,
        KNOWLEDGE_CHUNK_MAX_TOKENS=60,
        EMBEDDING_BATCH_SIZE=4,
        RATE_LIMIT_ENABLED=False,
        WS_INACTIVITY_TIMEOUT_SECONDS=10.0,
        WS_PLAYBACK_ACK_TIMEOUT_SECONDS=2.0,
        VAD_SILENCE_MS=600,
    )
    manager = ModelManager(settings)
    mock_tts = MockTTS()
    manager._vad = ScriptedVADProvider()  # type: ignore[assignment]
    manager._vad_state = "ready"
    manager._stt = MockSTT(text="What is the refund window in days?")  # type: ignore[assignment]
    manager._stt_state = "ready"
    manager._llm = _RAGVoiceMockLLM()  # type: ignore[assignment]
    manager._tts = mock_tts  # type: ignore[assignment]
    manager._tts_state = "ready"

    ing_mgr = IngestionManager(db_bind=engine, settings=settings, model_manager=manager)
    ing_mgr.start()

    def override_get_db():
        db = SessionLocal()
        try:
            yield db
        except Exception:
            db.rollback()
            raise
        finally:
            db.close()

    app.dependency_overrides[get_db] = override_get_db
    app.dependency_overrides[get_settings] = lambda: settings
    app.dependency_overrides[get_model_manager] = lambda: manager

    try:
        with TestClient(app) as client:
            app.state.model_manager = manager
            app.state.ingestion_manager = ing_mgr
            app.state.session_lock_manager = SessionLockManager()
            app.state.ws_manager = WebSocketManager()
            user_ctx = authenticate_client(
                client,
                SessionLocal,
                email="voice_rag@example.com",
                display_name="Voice RAG User",
                attach_to_client=True,
                settings=settings,
            )
            yield {"client": client, "tts": mock_tts, "user": user_ctx}
    finally:
        reset_shared_knowledge_cache()
        ing_mgr.shutdown(timeout=3.0)
        manager.shutdown()
        app.dependency_overrides.clear()
        engine.dispose()


def _wait_ready(client: TestClient, doc_id: str) -> None:
    deadline = time.monotonic() + 10.0
    while time.monotonic() < deadline:
        if client.get(f"/api/v1/documents/{doc_id}/status").json()["status"] == "ready":
            return
        time.sleep(0.05)
    raise AssertionError("Document did not reach ready status.")


def test_rest_and_websocket_voice_rag_integration(rag_voice_env) -> None:
    """Verify REST /voice, stateful /sessions/{id}/voice, WS RAG events, and TTS exclusion of metadata."""
    client: TestClient = rag_voice_env["client"]
    mock_tts: MockTTS = rag_voice_env["tts"]

    kb_id = client.post("/api/v1/knowledge-bases", json={"name": "Voice KB"}).json()["id"]
    agent_id = client.post(
        "/api/v1/agents",
        json={
            "name": "VoiceRAGAgent",
            "system_prompt": "You are a concise voice agent.",
            "rag_enabled": True,
            "retrieval_top_k": 3,
            "retrieval_min_similarity": 0.45,
            "knowledge_response_policy": "knowledge_only",
        },
    ).json()["id"]
    client.post(f"/api/v1/agents/{agent_id}/knowledge-bases", json={"knowledge_base_id": kb_id})

    up = client.post(
        f"/api/v1/knowledge-bases/{kb_id}/documents",
        files={
            "file": (
                "voice_policy.md",
                b"Customers get refunds within 17 days of delivery.",
                "text/markdown",
            )
        },
    ).json()
    doc_id = up["id"]
    _wait_ready(client, doc_id)

    # 1. Stateless POST /api/v1/voice carries RAG latency and sanitized headers
    wav = _make_wav_bytes()
    v_resp = client.post(
        "/api/v1/voice",
        data={"agent_id": agent_id},
        files={"audio": ("q.wav", wav, "audio/wav")},
    )
    assert v_resp.status_code == 200
    assert v_resp.headers["X-RAG-Grounded"] == "true"
    assert v_resp.headers["X-RAG-Status"] == "grounded"
    assert int(v_resp.headers["X-RAG-Source-Count"]) == 1
    assert "voice_policy.md" in v_resp.headers["X-RAG-Sources-Summary"]

    # 2. Stateful POST /api/v1/sessions/{id}/voice carries RAG headers + persists provenance
    sess_id = client.post("/api/v1/sessions", json={"agent_id": agent_id}).json()["id"]
    sv_resp = client.post(
        f"/api/v1/sessions/{sess_id}/voice",
        files={"audio": ("q.wav", wav, "audio/wav")},
    )
    assert sv_resp.status_code == 200
    assert sv_resp.headers["X-RAG-Grounded"] == "true"
    assert "voice_policy.md" in sv_resp.headers["X-RAG-Sources-Summary"]

    # 3. Real-time WebSocket WS /ws/voice/{session_id} emits retrieval events + does NOT synthesize metadata
    ticket = get_ws_ticket(client, sess_id)
    speech_chunk = float32_to_pcm16_le(np.full(512, 0.25, dtype=np.float32))
    silence_chunk = float32_to_pcm16_le(np.zeros(512, dtype=np.float32))

    seen_events: list[dict] = []
    seen_audio = 0
    with client.websocket_connect(f"/ws/voice/{sess_id}") as ws:
        ws.send_json({"type": "auth", "ticket": ticket})
        ready_msg = ws.receive_json()
        assert ready_msg["type"] == "ready"
        assert ready_msg["rag"]["rag_enabled"] is True
        assert ws.receive_json()["type"] == "listening"

        ws.send_bytes(speech_chunk)
        for _ in range(13):
            ws.send_bytes(silence_chunk)

        while True:
            pkt = ws.receive()
            if "bytes" in pkt and pkt["bytes"] is not None:
                seen_audio += 1
                continue
            if "text" in pkt and pkt["text"] is not None:
                import json

                evt = json.loads(pkt["text"])
                seen_events.append(evt)
                if evt["type"] == "turn_completed":
                    break

    types = [e["type"] for e in seen_events]
    assert "retrieval_started" in types
    assert "retrieval_completed" in types
    assert "knowledge_sources" in types
    assert seen_audio > 0

    ks_evt = [e for e in seen_events if e["type"] == "knowledge_sources"][0]
    assert ks_evt["session_id"] == sess_id
    assert ks_evt["turn_id"]
    assert len(ks_evt["sources"]) == 1
    assert ks_evt["sources"][0]["document_name"] == "voice_policy.md"

    done_evt = [e for e in seen_events if e["type"] == "turn_completed"][0]
    assert done_evt["metrics"]["rag_grounded"] is True
    assert done_evt["metrics"]["selected_chunk_count"] == 1
    assert "total_retrieval_latency_seconds" in done_evt["metrics"]

    # Verify TTS received spoken answer only, never similarity scores or chunk UUIDs
    spoken_all = " ".join(getattr(mock_tts, "spoken_texts", []))
    assert str(up["id"]) not in spoken_all
    assert "similarity" not in spoken_all.lower()
