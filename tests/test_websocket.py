"""Automated tests for WebSocket validation, audio buffering, and session lifecycle."""

from pathlib import Path
import time
import uuid

from alembic import command
from alembic.config import Config
from fastapi.testclient import TestClient
import numpy as np
import pytest
from sqlalchemy.orm import sessionmaker
from starlette.websockets import WebSocketDisconnect

from backend.core.config import Settings
from backend.core.database import create_db_engine, get_db
from backend.main import app
from backend.services.audio_buffer import (
    AudioBufferOverflowError,
    MalformedAudioFrameError,
    StreamingAudioBuffer,
    float32_to_pcm16_le,
    pcm16_le_to_float32,
)
from backend.services.model_manager import ModelManager
from backend.services.session_service import SessionLockManager
from backend.services.websocket_manager import WebSocketManager
from tests.conftest import authenticate_client, get_ws_ticket

PROJECT_ROOT = Path(__file__).resolve().parent.parent
ALEMBIC_INI_PATH = PROJECT_ROOT / "alembic.ini"


class ScriptedVADSession:
    """Deterministic VAD session emitting start/end based on frame RMS."""

    def __init__(self, threshold_rms: float = 0.05) -> None:
        self.threshold_rms = threshold_rms
        self.triggered = False
        self.silent_frames = 0

    def reset(self) -> None:
        self.triggered = False
        self.silent_frames = 0

    def process_frame(self, frame: np.ndarray):
        rms = float(np.sqrt(np.mean(frame ** 2)))
        if not self.triggered and rms >= self.threshold_rms:
            self.triggered = True
            self.silent_frames = 0
            return {"start": 0}
        if self.triggered:
            if rms < self.threshold_rms:
                self.silent_frames += 1
                if self.silent_frames >= 2:
                    self.triggered = False
                    return {"end": 1024}
            else:
                self.silent_frames = 0
        return None


class ScriptedVADProvider:
    def create_session(self, **_kwargs):
        return ScriptedVADSession()


@pytest.fixture()
def ws_env(tmp_path: Path):
    """Provide isolated SQLite DB, TestClient, and scripted VAD."""
    db_file = tmp_path / "test_ws.db"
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
                WS_INACTIVITY_TIMEOUT_SECONDS=5.0,
                WS_MAX_INCOMING_FRAME_BYTES=4096,
                VAD_MAX_SPEECH_SECONDS=1.0,
            )
            manager = ModelManager(settings)
            manager._vad = ScriptedVADProvider()  # type: ignore[assignment]
            manager._vad_state = "ready"
            app.state.model_manager = manager
            app.state.session_lock_manager = SessionLockManager()
            app.state.ws_manager = WebSocketManager()

            yield {
                "client": client,
                "manager": manager,
                "ws_manager": app.state.ws_manager,
                "lock_manager": app.state.session_lock_manager,
            }
    finally:
        app.dependency_overrides.clear()
        engine.dispose()


def _create_agent_and_session(client: TestClient, **agent_overrides) -> tuple[str, str]:
    agent = client.post(
        "/api/v1/agents",
        json={
            "name": "WS Agent",
            "system_prompt": "Be concise.",
            **agent_overrides,
        },
    ).json()
    sess = client.post("/api/v1/sessions", json={"agent_id": agent["id"]}).json()
    return agent["id"], sess["id"]


def test_audio_buffer_conversion_unaligned_frames_and_limits() -> None:
    """Verify PCM16 conversion, 512-sample frame slicing, pre-buffer, and limits."""
    samples = np.array([0.0, 0.5, -0.5, 1.0, -1.0], dtype=np.float32)
    pcm_bytes = float32_to_pcm16_le(samples)
    decoded = pcm16_le_to_float32(pcm_bytes)
    assert np.allclose(decoded, samples, atol=1e-4)

    with pytest.raises(MalformedAudioFrameError):
        pcm16_le_to_float32(b"")
    with pytest.raises(MalformedAudioFrameError):
        pcm16_le_to_float32(b"\x00\x01\x02")
    with pytest.raises(MalformedAudioFrameError):
        pcm16_le_to_float32(b"\x00" * 200, max_frame_bytes=100)

    # Unaligned 300-sample + 300-sample -> 1 frame (512) + 88 remainder -> +424 -> 2nd frame
    buf = StreamingAudioBuffer(
        sample_rate=16000,
        frame_size=512,
        pre_buffer_frames=2,
        max_utterance_seconds=0.1,  # 1600 samples max
        max_pending_frames=4,
    )
    f1 = buf.push_pcm16(float32_to_pcm16_le(np.ones(300, dtype=np.float32)))
    assert len(f1) == 0
    f2 = buf.push_pcm16(float32_to_pcm16_le(np.ones(300, dtype=np.float32)))
    assert len(f2) == 1 and f2[0].shape == (512,)

    buf.record_pre_speech(f2[0])
    buf.start_speech()
    assert buf.utterance_duration_seconds == pytest.approx(512 / 16000)

    # Exceeding max_pending_frames triggers AudioBufferOverflowError
    with pytest.raises(AudioBufferOverflowError):
        buf.push_pcm16(
            float32_to_pcm16_le(np.zeros(512 * 5, dtype=np.float32)),
            max_frame_bytes=65536,
        )


def test_websocket_handshake_origin_session_and_duplicate_guards(ws_env) -> None:
    """Verify origin validation, invalid/ended session rejection, and conflict guard."""
    client: TestClient = ws_env["client"]
    agent_id, sess_id = _create_agent_and_session(client)

    # Disallowed origin rejected
    with pytest.raises(WebSocketDisconnect):
        with client.websocket_connect(
            f"/ws/voice/{sess_id}",
            headers={"Origin": "https://evil.example"},
        ):
            pass

    # Invalid UUID rejected
    with pytest.raises(WebSocketDisconnect):
        with client.websocket_connect("/ws/voice/not-a-uuid"):
            pass

    # Unknown session receives unauthorized ticket / error and closes
    with client.websocket_connect(f"/ws/voice/{uuid.uuid4()}") as ws:
        ws.send_json({"type": "auth", "ticket": "omni_vt_invalid"})
        err = ws.receive_json()
        assert err["type"] == "error"
        assert err["code"] == "unauthorized"

    # Valid localhost origin connects with ticket and blocks duplicate socket for same session
    ticket1 = get_ws_ticket(client, sess_id)
    with client.websocket_connect(
        f"/ws/voice/{sess_id}",
        headers={"Origin": "http://127.0.0.1:8000"},
    ) as ws1:
        ws1.send_json({"type": "auth", "ticket": ticket1})
        ready = ws1.receive_json()
        listening = ws1.receive_json()
        assert ready["type"] == "ready"
        assert ready["input_audio_format"]["sample_rate"] == 16000
        assert ready["output_audio_format"]["sample_rate"] == 24000
        assert listening["type"] == "listening"

        ticket2 = get_ws_ticket(client, sess_id)
        with client.websocket_connect(f"/ws/voice/{sess_id}") as ws2:
            ws2.send_json({"type": "auth", "ticket": ticket2})
            conflict = ws2.receive_json()
            assert conflict["type"] == "error"
            assert conflict["code"] == "session_conflict"

    assert ws_env["ws_manager"].active_count == 0

    # Ended session cannot issue ticket or connect
    client.post(f"/api/v1/sessions/{sess_id}/end", json={"status": "completed"})
    assert client.post(f"/api/v1/sessions/{sess_id}/token").status_code == 422

    # Inactive agent session rejected for ticket
    agent2_id, sess2 = _create_agent_and_session(client)
    client.delete(f"/api/v1/agents/{agent2_id}")
    assert client.post(f"/api/v1/sessions/{sess2}/token").status_code == 422


def test_websocket_control_events_malformed_binary_and_inactivity(ws_env) -> None:
    """Verify ping/pong, invalid JSON, malformed binary frames, end_session, and timeout."""
    client: TestClient = ws_env["client"]
    _, sess_id = _create_agent_and_session(client)

    with client.websocket_connect(f"/ws/voice/{sess_id}") as ws:
        ws.send_json({"type": "auth", "ticket": get_ws_ticket(client, sess_id)})
        assert ws.receive_json()["type"] == "ready"
        assert ws.receive_json()["type"] == "listening"

        ws.send_json({"type": "ping"})
        assert ws.receive_json() == {"type": "pong", "session_id": sess_id}

        ws.send_text("{bad-json")
        bad_ctrl = ws.receive_json()
        assert bad_ctrl["type"] == "error"
        assert bad_ctrl["code"] == "invalid_control_message"

        # Odd-length binary PCM16 frame triggers recoverable error
        ws.send_bytes(b"\x01\x02\x03")
        bad_bin = ws.receive_json()
        assert bad_bin["type"] == "error"
        assert bad_bin["code"] == "invalid_audio_frame"

        # End session over WebSocket
        ws.send_json({"type": "end_session", "status": "completed"})
        ended = ws.receive_json()
        assert ended["type"] == "session_ended"
        assert ended["status"] == "completed"

    assert client.get(f"/api/v1/sessions/{sess_id}").json()["status"] == "completed"

    # Inactivity timeout closes idle socket cleanly
    ws_env["manager"]._settings.WS_INACTIVITY_TIMEOUT_SECONDS = 0.2
    _, sess2 = _create_agent_and_session(client)
    with client.websocket_connect(f"/ws/voice/{sess2}") as ws_idle:
        ws_idle.send_json({"type": "auth", "ticket": get_ws_ticket(client, sess2)})
        assert ws_idle.receive_json()["type"] == "ready"
        assert ws_idle.receive_json()["type"] == "listening"
        time.sleep(0.3)
        timeout_evt = ws_idle.receive_json()
        assert timeout_evt["type"] == "error"
        assert timeout_evt["code"] == "inactivity_timeout"


def test_browser_playground_and_static_assets_served(ws_env) -> None:
    """Verify GET /playground and static JS/CSS/AudioWorklet assets return HTTP 200."""
    client: TestClient = ws_env["client"]

    html_resp = client.get("/playground")
    assert html_resp.status_code == 200
    assert "OmniPlay Real-Time Voice Playground" in html_resp.text

    css_resp = client.get("/playground/static/styles.css")
    assert css_resp.status_code == 200

    js_resp = client.get("/playground/static/app.js")
    assert js_resp.status_code == 200
    assert "pcm16-capture-processor" in js_resp.text

    worklet_resp = client.get("/playground/static/audio-worklet.js")
    assert worklet_resp.status_code == 200
    assert "registerProcessor" in worklet_resp.text


def test_vad_session_false_speech_rejection_and_ws_recovery(ws_env) -> None:
    """Verify VADSession cancels transient single-frame clicks while keeping normal speech."""
    from engine.vad import VADSession

    class _MockVADProvider:
        def __init__(self, probs):
            self._probs = iter(probs)

        def infer(self, *_args, **_kwargs):
            return next(self._probs, 0.0), None, None

    # 1 frame at 0.55 followed by silence -> cancelled as false_speech
    probs_click = [0.55] + [0.05] * 20
    sess_click = VADSession(
        _MockVADProvider(probs_click),  # type: ignore[arg-type]
        silence_ms=500,
        min_speech_ms=128,
    )
    events = [sess_click.process_frame(np.zeros(512, dtype=np.float32)) for _ in probs_click]
    non_null = [e for e in events if e is not None]
    assert non_null[0].get("start") is not None
    assert any("cancel" in e and e["reason"] == "false_speech" for e in non_null)
    assert not any("end" in e for e in non_null)

    # 6 frames (~192 ms) >= 0.70 followed by silence -> valid speech end
    probs_word = [0.85] * 6 + [0.05] * 20
    sess_word = VADSession(
        _MockVADProvider(probs_word),  # type: ignore[arg-type]
        silence_ms=500,
        min_speech_ms=128,
    )
    events_word = [sess_word.process_frame(np.zeros(512, dtype=np.float32)) for _ in probs_word]
    non_null_word = [e for e in events_word if e is not None]
    assert any("end" in e and e["active_speech_ms"] >= 128 for e in non_null_word)
