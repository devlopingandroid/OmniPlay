"""Automated real-time WebSocket voice pipeline and persistence tests."""

from pathlib import Path

from alembic import command
from alembic.config import Config
from fastapi.testclient import TestClient
import numpy as np
import pytest
from sqlalchemy.orm import sessionmaker

from backend.core.config import Settings
from backend.core.database import create_db_engine, get_db
from backend.main import app
from backend.services.audio_buffer import float32_to_pcm16_le, pcm16_le_to_float32
from backend.services.model_manager import ModelManager
from backend.services.session_service import SessionLockManager
from backend.services.websocket_manager import WebSocketManager
from tests.conftest import authenticate_client, get_ws_ticket
from tests.test_conversation import MemoryAwareMockLLM, MockSTT, MockTTS
from tests.test_websocket import ScriptedVADProvider

PROJECT_ROOT = Path(__file__).resolve().parent.parent
ALEMBIC_INI_PATH = PROJECT_ROOT / "alembic.ini"


def _speech_chunk(samples: int = 512, amp: float = 0.25) -> bytes:
    return float32_to_pcm16_le(np.full(samples, amp, dtype=np.float32))


def _silence_chunk(samples: int = 512) -> bytes:
    return float32_to_pcm16_le(np.zeros(samples, dtype=np.float32))


@pytest.fixture()
def realtime_env(tmp_path: Path):
    """Provide isolated SQLite DB, TestClient, and mocked STT/LLM/TTS/VAD."""
    db_file = tmp_path / "test_realtime.db"
    database_url = f"sqlite:///{db_file}"

    cfg = Config(str(ALEMBIC_INI_PATH))
    cfg.set_main_option("sqlalchemy.url", database_url)
    command.upgrade(cfg, "head")

    engine = create_db_engine(database_url)
    testing_session_local = sessionmaker(
        bind=engine,
        autocommit=False,
        autoflush=False,
        expire_on_commit=False,
    )

    def override_get_db():
        db = testing_session_local()
        try:
            yield db
        except Exception:
            db.rollback()
            raise
        finally:
            db.close()

    app.dependency_overrides[get_db] = override_get_db

    try:
        with TestClient(app) as client:
            authenticate_client(client, testing_session_local)
            settings = Settings(
                DATABASE_URL=database_url,
                MAX_CONCURRENT_INFERENCE=1,
                INFERENCE_ACQUIRE_TIMEOUT_SECONDS=0.05,
                WS_INACTIVITY_TIMEOUT_SECONDS=10.0,
                WS_PLAYBACK_ACK_TIMEOUT_SECONDS=2.0,
                VAD_SILENCE_MS=600,
                VAD_MAX_SPEECH_SECONDS=30.0,
            )
            manager = ModelManager(settings)
            mock_vad = ScriptedVADProvider()
            mock_stt = MockSTT(text="My name is Yash.")
            mock_llm = MemoryAwareMockLLM()
            mock_tts = MockTTS()

            manager._vad = mock_vad  # type: ignore[assignment]
            manager._vad_state = "ready"
            manager._stt = mock_stt  # type: ignore[assignment]
            manager._stt_state = "ready"
            manager._llm = mock_llm  # type: ignore[assignment]
            manager._tts = mock_tts  # type: ignore[assignment]
            manager._tts_state = "ready"

            app.state.model_manager = manager
            app.state.session_lock_manager = SessionLockManager()
            app.state.ws_manager = WebSocketManager()

            yield {
                "client": client,
                "manager": manager,
                "stt": mock_stt,
                "llm": mock_llm,
                "tts": mock_tts,
                "ws_manager": app.state.ws_manager,
                "lock_manager": app.state.session_lock_manager,
            }
    finally:
        app.dependency_overrides.clear()
        engine.dispose()


def _create_agent_and_session(client: TestClient) -> tuple[str, str]:
    agent = client.post(
        "/api/v1/agents",
        json={
            "name": "Realtime Agent",
            "system_prompt": "Answer concisely.",
            "voice": "af_heart",
        },
    ).json()
    sess = client.post("/api/v1/sessions", json={"agent_id": agent["id"]}).json()
    return agent["id"], sess["id"]


def _drive_turn(ws, *, pre_silence: int = 1, speech_frames: int = 2, post_silence: int = 2):
    events = []
    audio_bytes = bytearray()

    for _ in range(pre_silence):
        ws.send_bytes(_silence_chunk())
    for _ in range(speech_frames):
        ws.send_bytes(_speech_chunk())
    for _ in range(post_silence):
        ws.send_bytes(_silence_chunk())

    while True:
        msg = ws.receive()
        if msg.get("text") is not None:
            import json

            evt = json.loads(msg["text"])
            events.append(evt)
            if evt["type"] in ("turn_completed", "error"):
                break
        elif msg.get("bytes") is not None:
            audio_bytes.extend(msg["bytes"])

    return events, bytes(audio_bytes)


def test_realtime_voice_turn_streaming_order_persistence_and_reconnect(
    realtime_env,
) -> None:
    """Verify full WS voice pipeline, event order, half-duplex playback_done, and recall."""
    client: TestClient = realtime_env["client"]
    mock_stt: MockSTT = realtime_env["stt"]
    _, sess_id = _create_agent_and_session(client)

    with client.websocket_connect(f"/ws/voice/{sess_id}") as ws:
        ws.send_json({"type": "auth", "ticket": get_ws_ticket(client, sess_id)})
        assert ws.receive_json()["type"] == "ready"
        assert ws.receive_json()["type"] == "listening"

        # Turn 1: "My name is Yash."
        events1, pcm1 = _drive_turn(ws)
        types1 = [e["type"] for e in events1]
        assert types1[:6] == [
            "speech_started",
            "speech_ended",
            "transcribing",
            "transcript",
            "thinking",
            "assistant_text_delta",
        ]
        assert "audio_start" in types1
        assert "audio_end" in types1
        assert types1[-1] == "turn_completed"

        audio_start_evt = next(e for e in events1 if e["type"] == "audio_start")
        assert audio_start_evt["sample_rate"] == 24000
        assert audio_start_evt["encoding"] == "pcm_s16le"
        assert audio_start_evt["channels"] == 1
        assert len(pcm1) > 0
        assert pcm16_le_to_float32(pcm1).size > 0

        completed_evt = events1[-1]
        assert completed_evt["metrics"]["stt_latency_seconds"] >= 0
        assert completed_evt["metrics"]["turn_total_seconds"] >= 0

        # Half-duplex check: audio sent BEFORE playback_done must be ignored
        ws.send_bytes(_speech_chunk())
        ws.send_json({"type": "ping"})
        assert ws.receive_json()["type"] == "pong"

        # Acknowledge playback completion -> server resumes listening
        ws.send_json({"type": "playback_done"})
        assert ws.receive_json()["type"] == "listening"

    # Reconnect to same session and ask "What is my name?"
    mock_stt.text = "What is my name?"
    with client.websocket_connect(f"/ws/voice/{sess_id}") as ws2:
        ws2.send_json({"type": "auth", "ticket": get_ws_ticket(client, sess_id)})
        assert ws2.receive_json()["type"] == "ready"
        assert ws2.receive_json()["type"] == "listening"

        events2, pcm2 = _drive_turn(ws2)
        assert events2[-1]["type"] == "turn_completed"
        assert events2[-1]["response"] == "Your name is Yash."
        assert len(pcm2) > 0
        ws2.send_json({"type": "playback_done"})
        assert ws2.receive_json()["type"] == "listening"

    # Verify both turns persisted in chronological order via REST API
    hist = client.get(f"/api/v1/sessions/{sess_id}/messages").json()
    assert hist["total"] == 4
    assert [m["content"] for m in hist["items"]] == [
        "My name is Yash.",
        events1[-1]["response"],
        "What is my name?",
        "Your name is Yash.",
    ]
    assert realtime_env["ws_manager"].active_count == 0
    assert realtime_env["lock_manager"].active_lock_count == 0


def test_realtime_empty_transcription_capacity_and_model_failure_recovery(
    realtime_env,
) -> None:
    """Verify recoverable errors return to listening without corrupting history."""
    client: TestClient = realtime_env["client"]
    mock_stt: MockSTT = realtime_env["stt"]
    mock_llm: MemoryAwareMockLLM = realtime_env["llm"]
    manager: ModelManager = realtime_env["manager"]

    _, sess_id = _create_agent_and_session(client)

    with client.websocket_connect(f"/ws/voice/{sess_id}") as ws:
        ws.send_json({"type": "auth", "ticket": get_ws_ticket(client, sess_id)})
        assert ws.receive_json()["type"] == "ready"
        assert ws.receive_json()["type"] == "listening"

        # 1. Empty transcription -> recoverable error + auto-resume listening
        mock_stt.text = "   "
        events_empty, _ = _drive_turn(ws)
        assert events_empty[-1]["type"] == "error"
        assert events_empty[-1]["code"] == "empty_transcription"
        assert events_empty[-1]["recoverable"] is True
        assert ws.receive_json()["type"] == "listening"

        # 2. Capacity saturation -> capacity_exceeded + auto-resume listening
        mock_stt.text = "Hello"
        assert manager.try_acquire_inference_slot() is True
        try:
            events_cap, _ = _drive_turn(ws)
            assert events_cap[-1]["type"] == "error"
            assert events_cap[-1]["code"] == "capacity_exceeded"
            assert ws.receive_json()["type"] == "listening"
        finally:
            manager.release_inference_slot()

        # 3. Ollama failure -> model_unavailable + no partial DB writes
        mock_llm.fail = True
        events_fail, _ = _drive_turn(ws)
        assert events_fail[-1]["type"] == "error"
        assert events_fail[-1]["code"] == "model_unavailable"
        assert ws.receive_json()["type"] == "listening"

    hist = client.get(f"/api/v1/sessions/{sess_id}/messages").json()
    assert hist["total"] == 0
    assert realtime_env["lock_manager"].active_lock_count == 0


def test_realtime_session_isolation_across_two_sessions(realtime_env) -> None:
    """Verify two distinct sessions stay isolated over WebSockets."""
    client: TestClient = realtime_env["client"]
    mock_stt: MockSTT = realtime_env["stt"]
    agent_id, sess_a = _create_agent_and_session(client)
    sess_b = client.post("/api/v1/sessions", json={"agent_id": agent_id}).json()["id"]

    with client.websocket_connect(f"/ws/voice/{sess_a}") as ws_a:
        ws_a.send_json({"type": "auth", "ticket": get_ws_ticket(client, sess_a)})
        assert ws_a.receive_json()["type"] == "ready"
        assert ws_a.receive_json()["type"] == "listening"
        mock_stt.text = "My name is Yash."
        ev_a, _ = _drive_turn(ws_a)
        assert ev_a[-1]["type"] == "turn_completed"
        ws_a.send_json({"type": "playback_done"})
        assert ws_a.receive_json()["type"] == "listening"

    with client.websocket_connect(f"/ws/voice/{sess_b}") as ws_b:
        ws_b.send_json({"type": "auth", "ticket": get_ws_ticket(client, sess_b)})
        assert ws_b.receive_json()["type"] == "ready"
        assert ws_b.receive_json()["type"] == "listening"
        mock_stt.text = "What is my name?"
        ev_b, _ = _drive_turn(ws_b)
        assert ev_b[-1]["type"] == "turn_completed"
        assert ev_b[-1]["response"] == "I do not know your name yet."


def test_sentence_buffer_first_clause_split_and_warmup_endpoint(realtime_env) -> None:
    """Verify SentenceBuffer early first-clause splitting and /models/warmup auth & status."""
    from engine.text_buffer import SentenceBuffer

    buf = SentenceBuffer(min_chars=10, max_chars=96, first_clause_min_chars=12, first_chunk_max_chars=44)
    emitted = buf.add("Hello there, I am doing great today, ")
    assert emitted == ["Hello there,"]
    emitted2 = buf.add("and how about you, my friend? ")
    # After first clause, commas should NOT split; waits for sentence punctuation.
    assert emitted2 == ["I am doing great today, and how about you, my friend?"]

    # Word-boundary split when no punctuation appears before first_chunk_max_chars
    buf_nopunct = SentenceBuffer(min_chars=10, max_chars=96, first_clause_min_chars=12, first_chunk_max_chars=44)
    emitted_np = buf_nopunct.add("I am very happy to help you with whatever question you have ")
    assert len(emitted_np) == 1
    assert len(emitted_np[0]) <= 44
    assert emitted_np[0] == "I am very happy to help you with whatever"

    client: TestClient = realtime_env["client"]
    resp = client.post("/api/v1/models/warmup")
    assert resp.status_code == 200
    data = resp.json()
    assert "models" in data
    assert "stt" in data["models"] and "tts" in data["models"]

    # Unauthenticated request to /models/warmup must fail
    unauth = TestClient(app)
    assert unauth.post("/api/v1/models/warmup").status_code == 401


def test_hallucination_guard_and_stage_timing_breakdown(realtime_env) -> None:
    """Verify repetitive/hum hallucination guard preserves short speech and separated metrics."""
    from types import SimpleNamespace
    from engine.stt import STTProvider, is_hallucinated_transcript

    # Legitimate short responses must NOT be rejected
    for valid in ("Yes.", "No.", "Hi", "Okay.", "Hello!", "Stop", "Yash"):
        assert is_hallucinated_transcript(valid) is False

    # Degenerate hum / repetitive loops MUST be rejected
    for bogus in ("HMMMMMMMMMM", "hmm", "uhh mm", "you you you you", "hmhmhmhm"):
        assert is_hallucinated_transcript(bogus) is True

    # Segment-level no_speech_prob filtering on STTProvider.transcribe
    fake_stt = STTProvider.__new__(STTProvider)
    fake_stt.model_size = "small"
    fake_stt.default_language = "en"
    fake_stt.beam_size = 1

    class _FakeModel:
        def __init__(self, segs):
            self._segs = segs

        def transcribe(self, *_args, **_kwargs):
            return iter(self._segs), SimpleNamespace(duration=1.41, language="en")

    fake_stt.model = _FakeModel([
        SimpleNamespace(text="you", no_speech_prob=0.90, avg_logprob=-0.96, compression_ratio=0.3),
        SimpleNamespace(text="HMMMMMM", no_speech_prob=0.10, avg_logprob=-0.50, compression_ratio=3.1),
    ])
    res_filtered = fake_stt.transcribe(np.full(16000, 0.1, dtype=np.float32))
    assert res_filtered["text"] == ""
    assert res_filtered["rejected_segments"] == 2
    assert res_filtered["preprocess_time_seconds"] >= 0.0
    assert res_filtered["infer_time_seconds"] >= 0.0

    fake_stt.model = _FakeModel([
        SimpleNamespace(text="Yes.", no_speech_prob=0.02, avg_logprob=-0.62, compression_ratio=0.33),
    ])
    res_valid = fake_stt.transcribe(np.full(16000, 0.1, dtype=np.float32))
    assert res_valid["text"] == "Yes."
    assert res_valid["rejected_segments"] == 0

    # Verify separated stage timing keys in WS turn_completed metrics
    client: TestClient = realtime_env["client"]
    _, sess_id = _create_agent_and_session(client)
    with client.websocket_connect(f"/ws/voice/{sess_id}") as ws:
        ws.send_json({"type": "auth", "ticket": get_ws_ticket(client, sess_id)})
        assert ws.receive_json()["type"] == "ready"
        assert ws.receive_json()["type"] == "listening"
        events, _ = _drive_turn(ws)
        metrics = events[-1]["metrics"]
        for key in (
            "stt_load_seconds",
            "stt_preprocess_seconds",
            "stt_infer_seconds",
            "sentence_buffer_delay_seconds",
            "tts_load_seconds",
            "tts_queue_wait_seconds",
            "tts_first_chunk_seconds",
            "tts_total_latency_seconds",
            "time_to_first_audio_seconds",
            "time_to_first_audio_sent_seconds",
            "turn_total_seconds",
        ):
            assert key in metrics
        ws.send_json({"type": "playback_done"})
        assert ws.receive_json()["type"] == "listening"
