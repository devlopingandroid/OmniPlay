"""Phase 5.9 regression tests for voice-friendly speech normalization and streaming chunk preservation."""

from __future__ import annotations

import io
import wave

from fastapi.testclient import TestClient
import numpy as np
from sqlalchemy.orm import sessionmaker

from backend.core.config import Settings, get_settings
from backend.core.database import create_db_engine, get_db
from backend.main import app
from backend.services.ingestion_manager import IngestionManager
from backend.services.model_manager import ModelManager, get_model_manager
from backend.services.session_service import SessionLockManager
from backend.services.websocket_manager import WebSocketManager
from engine.text_buffer import SentenceBuffer
from engine.voice_normalization import normalize_text_for_speech
from tests.conftest import authenticate_client, upgrade_temp_db


def test_voice_normalization_handles_latex_currency_markdown_urls_and_preserves_ids() -> None:
    """Verify LaTeX vs currency distinction, percent/rupee expansion, Markdown/JSON strip, and ID safety."""
    assert normalize_text_for_speech("$90$") == "90"
    assert normalize_text_for_speech("Result is $ 347 \\times 829 $.") == "Result is 347 times 829."
    assert normalize_text_for_speech("18% of 500 = 90") == "18 percent of 500 = 90"
    assert normalize_text_for_speech("Costs ₹749/month.") == "Costs 749 rupees per month."
    assert normalize_text_for_speech("Costs $90 and returns $120.") == "Costs 90 dollars and returns 120 dollars."
    assert normalize_text_for_speech("Temperature is -5.5 degrees Celsius at 3.14 rad.") == (
        "Temperature is -5.5 degrees Celsius at 3.14 rad."
    )
    assert normalize_text_for_speech("Order **NR-1001** arrives at 14:00.") == (
        "Order NR-1001 arrives at 14:00."
    )
    assert normalize_text_for_speech(
        "### Summary\n- Item A\n- `get_order_status` ready\nSee https://northstar.example.com/orders?id=1"
    ) == "Summary. Item A. get_order_status ready. See northstar.example.com"
    assert normalize_text_for_speech(
        "<tool_call>{\"name\":\"x\"}</tool_call>Booking confirmed. ```python\nprint(1)\n```"
    ) == "Booking confirmed. code snippet omitted"


def test_sentence_buffer_does_not_split_inside_inline_latex_math() -> None:
    """Verify SentenceBuffer waits for closing math $ instead of corrupting '$ 347 * 829 $' chunks."""
    sb = SentenceBuffer(min_chars=6, max_chars=40, first_chunk_max_chars=18)
    emitted = sb.add("Result is $347 ")
    assert emitted == []
    emitted.extend(sb.add("\\times 829$. Next?"))
    assert any("$347 \\times 829$" in s for s in emitted)


def test_voice_endpoint_normalizes_tts_input_while_preserving_original_chat_history(tmp_path) -> None:
    """Verify REST /sessions/{id}/voice speaks normalized text while storing original markdown cleanly."""
    spoken_inputs: list[str] = []

    class _CapturingTTS:
        sample_rate = 24000

        def synthesize_pcm(self, text: str, voice: str = "af_heart", speed: float = 1.0):
            spoken_inputs.append(text)
            return np.zeros(1200, dtype=np.float32), {
                "processing_time_seconds": 0.01,
                "audio_duration_seconds": 0.05,
            }

    class _RichSTT:
        def transcribe(self, audio, **kwargs):
            return {
                "text": "What is my plan price?",
                "language": "en",
                "processing_time_seconds": 0.01,
                "audio_duration_seconds": 0.5,
            }

    class _RichLLM:
        health_state = "ready"

        def health(self):
            return {"status": "ready"}

        def generate_stateless(self, **kwargs):
            return (
                "The **Orion Plan** costs ₹749/month with $18\\%$ tax.",
                {"ttft_seconds": 0.01, "total_latency_seconds": 0.02},
            )

    db_url = f"sqlite:///{tmp_path / 'p59_norm_voice.db'}"
    upgrade_temp_db(db_url)
    settings = Settings(DATABASE_URL=db_url, JWT_SECRET_KEY="n" * 48, RATE_LIMIT_ENABLED=False)
    engine = create_db_engine(db_url)
    sf = sessionmaker(bind=engine, autocommit=False, autoflush=False, expire_on_commit=False)
    manager = ModelManager(settings)
    manager._stt = _RichSTT()  # type: ignore[assignment]
    manager._stt_state = "ready"
    manager._tts = _CapturingTTS()  # type: ignore[assignment]
    manager._tts_state = "ready"
    manager._llm = _RichLLM()  # type: ignore[assignment]

    def _db_dep():
        db = sf()
        try:
            yield db
        finally:
            db.close()

    app.dependency_overrides[get_db] = _db_dep
    app.dependency_overrides[get_settings] = lambda: settings
    app.dependency_overrides[get_model_manager] = lambda: manager

    t_axis = np.linspace(0, 0.4, 6400, dtype=np.float32)
    sine = (0.2 * np.sin(2.0 * np.pi * 440.0 * t_axis) * 32767.0).astype("<i2").tobytes()
    wav_buf = io.BytesIO()
    with wave.open(wav_buf, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(16000)
        wf.writeframes(sine)

    try:
        with TestClient(app) as client:
            app.state.model_manager = manager
            app.state.ingestion_manager = IngestionManager(db_bind=engine, settings=settings, model_manager=manager)
            app.state.session_lock_manager = SessionLockManager()
            app.state.ws_manager = WebSocketManager()
            auth = authenticate_client(client, sf, email="norm@example.com", password="Password123!", settings=settings)
            ah = auth["headers"]
            aid = client.post("/api/v1/agents", headers=ah, json={"name": "Ava", "system_prompt": "You are Ava."}).json()["id"]
            sid = client.post("/api/v1/sessions", headers=ah, json={"agent_id": aid}).json()["id"]

            resp = client.post(
                f"/api/v1/sessions/{sid}/voice",
                headers=ah,
                files={"audio": ("q.wav", wav_buf.getvalue(), "audio/wav")},
            )
            assert resp.status_code == 200
            assert len(spoken_inputs) == 1
            assert "749 rupees per month" in spoken_inputs[0]
            assert "18 percent" in spoken_inputs[0]
            assert "**" not in spoken_inputs[0]

            msgs = client.get(f"/api/v1/sessions/{sid}/messages", headers=ah).json()["items"]
            assistant_msg = [m for m in msgs if m["role"] == "assistant"][-1]["content"]
            assert "**Orion Plan**" in assistant_msg
            assert "₹749/month" in assistant_msg
    finally:
        manager.shutdown()
        app.dependency_overrides.clear()
        engine.dispose()
