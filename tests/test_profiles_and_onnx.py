"""Deterministic integration tests for Phase 4 profiles, ONNX TTS, and vocabulary hints."""

from __future__ import annotations

import io
from pathlib import Path
from types import SimpleNamespace

from alembic import command
from alembic.config import Config
from fastapi.testclient import TestClient
import numpy as np
import pytest
import soundfile as sf
from sqlalchemy.orm import sessionmaker

from backend.core.config import Settings
from backend.core.database import create_db_engine, get_db
from backend.main import app
from backend.services.model_manager import ModelInitializationError, ModelManager
from backend.services.session_service import SessionLockManager
from backend.services.websocket_manager import WebSocketManager
from engine.stt import (
    MAX_VOCABULARY_HINTS_CHARS,
    STTProvider,
    is_hallucinated_transcript,
    normalize_vocabulary_hints,
)
from engine.tts_onnx import ONNXTTSProvider
from tests.conftest import authenticate_client, get_ws_ticket
from tests.test_conversation import MemoryAwareMockLLM, MockTTS
from tests.test_websocket import ScriptedVADProvider

PROJECT_ROOT = Path(__file__).resolve().parent.parent
ALEMBIC_INI_PATH = PROJECT_ROOT / "alembic.ini"


def _make_wav_bytes(duration_seconds: float = 0.4, sample_rate: int = 16000) -> bytes:
    samples = np.full(int(duration_seconds * sample_rate), 0.1, dtype=np.float32)
    buf = io.BytesIO()
    sf.write(buf, samples, sample_rate, format="WAV", subtype="PCM_16")
    return buf.getvalue()


@pytest.fixture()
def phase4_env(tmp_path: Path):
    """Provide isolated SQLite DB, TestClient, and configurable ModelManager."""
    db_file = tmp_path / "test_phase4.db"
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
            yield {
                "client": client,
                "session_factory": testing_session_local,
                "database_url": database_url,
            }
    finally:
        app.dependency_overrides.clear()
        engine.dispose()


def test_models_catalogue_exposes_three_profiles_and_hindi_disclaimer(phase4_env) -> None:
    """Verify /api/v1/models exposes Fast, Balanced, and High Accuracy without Qwen3 4B."""
    client: TestClient = phase4_env["client"]
    resp = client.get("/api/v1/models")
    assert resp.status_code == 200
    data = resp.json()

    assert data["default_profile"] == "fast"
    assert data["availability_verified"] is False
    profiles = {p["id"]: p for p in data["profiles"]}
    assert set(profiles.keys()) == {"fast", "balanced", "high_accuracy"}

    assert profiles["fast"]["stt_model"] == "base.en"
    assert profiles["fast"]["stt_beam_size"] == 1
    assert profiles["fast"]["tts_runtime"] == "onnx"
    assert profiles["fast"]["llm_model"] == "qwen3:1.7b"
    assert profiles["fast"]["is_default"] is True
    assert profiles["fast"]["multilingual_stt_supported"] is False

    assert profiles["balanced"]["stt_model"] == "base.en"
    assert profiles["balanced"]["tts_runtime"] == "pytorch"

    assert profiles["high_accuracy"]["stt_model"] == "small"
    assert profiles["high_accuracy"]["stt_beam_size"] == 3
    assert profiles["high_accuracy"]["tts_runtime"] == "onnx"
    assert profiles["high_accuracy"]["llm_model"] == "qwen3:1.7b"
    assert profiles["high_accuracy"]["multilingual_stt_supported"] is True
    assert "hi" in profiles["high_accuracy"]["stt_supported_languages"]
    assert profiles["high_accuracy"]["tts_hindi_supported"] is False


def test_profile_selection_english_validation_and_persistence(phase4_env) -> None:
    """Verify profile presets, English-only STT rejections, and vocabulary persistence."""
    client: TestClient = phase4_env["client"]

    # English-only STT/profile MUST reject Hindi cleanly
    bad_fast_hi = client.post(
        "/api/v1/agents",
        json={
            "name": "Bad Fast Hindi",
            "system_prompt": "Helpful assistant.",
            "model_profile": "fast",
            "language": "hi",
        },
    )
    assert bad_fast_hi.status_code == 422

    bad_explicit_base_en = client.post(
        "/api/v1/agents",
        json={
            "name": "Bad Explicit BaseEn",
            "system_prompt": "Helpful assistant.",
            "stt_model": "base.en",
            "language": "es",
        },
    )
    assert bad_explicit_base_en.status_code == 422

    # Balanced profile persists base.en + pytorch fallback
    balanced_resp = client.post(
        "/api/v1/agents",
        json={
            "name": "Balanced Agent",
            "system_prompt": "Helpful assistant.",
            "model_profile": "balanced",
            "vocabulary_hints": "OmniPlay, Kokoro\nFastAPI",
        },
    )
    assert balanced_resp.status_code == 201, balanced_resp.text
    bal = balanced_resp.json()
    assert bal["model_profile"] == "balanced"
    assert bal["stt_model"] == "base.en"
    assert bal["stt_beam_size"] == 1
    assert bal["tts_runtime"] == "pytorch"
    assert bal["vocabulary_hints"] == "OmniPlay, Kokoro, FastAPI"

    # Switching Balanced agent to Hindi without updating profile/STT rejects cleanly
    bad_patch = client.patch(
        f"/api/v1/agents/{bal['id']}",
        json={"language": "hi"},
    )
    assert bad_patch.status_code == 422

    # High Accuracy supports multilingual Hindi STT + ONNX TTS
    hi_resp = client.patch(
        f"/api/v1/agents/{bal['id']}",
        json={"model_profile": "high_accuracy", "language": "hi"},
    )
    assert hi_resp.status_code == 200, hi_resp.text
    hi_agent = hi_resp.json()
    assert hi_agent["model_profile"] == "high_accuracy"
    assert hi_agent["stt_model"] == "small"
    assert hi_agent["stt_beam_size"] == 3
    assert hi_agent["tts_runtime"] == "onnx"
    assert hi_agent["language"] == "hi"


def test_session_snapshot_preserves_profile_and_vocabulary_across_agent_edits(phase4_env) -> None:
    """Verify ongoing sessions retain immutable snapshots after parent agent changes."""
    client: TestClient = phase4_env["client"]
    created = client.post(
        "/api/v1/agents",
        json={
            "name": "Snapshot Profile Agent",
            "system_prompt": "You are Ava, concise assistant.",
            "model_profile": "fast",
            "vocabulary_hints": "OmniPlay, Qwen3",
        },
    )
    assert created.status_code == 201
    agent_id = created.json()["id"]

    sess_resp = client.post("/api/v1/sessions", json={"agent_id": agent_id})
    assert sess_resp.status_code == 201
    sess = sess_resp.json()
    assert sess["snapshot_model_profile"] == "fast"
    assert sess["snapshot_stt_model"] == "base.en"
    assert sess["snapshot_stt_beam_size"] == 1
    assert sess["snapshot_tts_runtime"] == "onnx"
    assert sess["snapshot_vocabulary_hints"] == "OmniPlay, Qwen3"

    # Modify parent agent to High Accuracy with new vocabulary
    upd = client.patch(
        f"/api/v1/agents/{agent_id}",
        json={"model_profile": "high_accuracy", "vocabulary_hints": "Bengaluru, FastAPI"},
    )
    assert upd.status_code == 200

    # Session snapshot stays untouched
    fetched = client.get(f"/api/v1/sessions/{sess['id']}")
    assert fetched.status_code == 200
    snap = fetched.json()
    assert snap["snapshot_model_profile"] == "fast"
    assert snap["snapshot_stt_model"] == "base.en"
    assert snap["snapshot_stt_beam_size"] == 1
    assert snap["snapshot_tts_runtime"] == "onnx"
    assert snap["snapshot_vocabulary_hints"] == "OmniPlay, Qwen3"


def test_onnx_provider_interface_errors_and_optional_real_assets(tmp_path: Path) -> None:
    """Verify ONNX TTS refuses missing assets loudly and runs real ONNX assets when staged."""
    missing_model = tmp_path / "missing.onnx"
    missing_voices = tmp_path / "missing.bin"
    with pytest.raises(FileNotFoundError):
        ONNXTTSProvider(model_path=missing_model, voices_path=missing_voices)

    real_model = PROJECT_ROOT / "models" / "kokoro-onnx" / "kokoro-v1.0.onnx"
    real_voices = PROJECT_ROOT / "models" / "kokoro-onnx" / "voices-v1.0.bin"
    if not real_model.is_file() or not real_voices.is_file():
        pytest.skip("Local kokoro-onnx assets not staged in models/kokoro-onnx/.")

    tts = ONNXTTSProvider(
        voice="af_heart",
        intra_op_threads=4,
        inter_op_threads=1,
        model_path=real_model,
        voices_path=real_voices,
    )
    assert tts.sample_rate == 24000
    assert tts.runtime == "onnx"
    assert "af_heart" in tts.available_voices

    with pytest.raises(ValueError):
        list(tts.stream_pcm("Hello", voice="nonexistent_voice"))

    chunks = list(tts.stream_pcm("Hello.", voice="af_heart", speed=1.0))
    assert len(chunks) >= 1
    pcm, meta = chunks[0]
    assert pcm.dtype == np.float32
    assert pcm.size > 0
    assert meta["sample_rate"] == 24000

    full_audio, metrics = tts.synthesize_pcm("Hello again.", voice="af_heart", speed=1.0)
    assert full_audio.dtype == np.float32
    assert metrics["audio_duration_seconds"] > 0.0
    assert metrics["processing_time_seconds"] > 0.0


def test_model_manager_single_slot_switching_and_fallback(monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify bounded single-slot reuse, ONNX/PyTorch switching, and non-silent failures."""
    events: list[tuple[str, str]] = []

    class FakeONNX:
        sample_rate = 24000

        def __init__(self, **_kwargs) -> None:
            events.append(("init", "onnx"))

        def warmup(self) -> float:
            return 0.01

    class FakePyTorch:
        sample_rate = 24000

        def __init__(self, **_kwargs) -> None:
            events.append(("init", "pytorch"))

        def warmup(self) -> float:
            return 0.01

    class FakeSTT:
        def __init__(self, model_size="base.en", **_kwargs) -> None:
            events.append(("stt", model_size))
            self.model_size = model_size

    monkeypatch.setattr("backend.services.model_manager.ONNXTTSProvider", FakeONNX)
    monkeypatch.setattr("backend.services.model_manager.TTSProvider", FakePyTorch)
    monkeypatch.setattr("backend.services.model_manager.STTProvider", FakeSTT)

    manager = ModelManager(Settings(PRELOAD_MODELS_ON_STARTUP=False, WARMUP_MODELS_ON_LOAD=False))
    try:
        t1 = manager.get_tts()
        t2 = manager.get_tts("onnx")
        assert t1 is t2
        assert isinstance(t1, FakeONNX)

        # Fallback to PyTorch swaps the single TTS slot cleanly
        t3 = manager.get_tts("pytorch")
        assert isinstance(t3, FakePyTorch)
        assert manager._tts_runtime == "pytorch"

        s1 = manager.get_stt("base.en")
        s2 = manager.get_stt("base.en")
        assert s1 is s2
        s3 = manager.get_stt("small")
        assert s3 is not s1
        assert manager._stt_model_id == "small"
        assert events == [
            ("init", "onnx"),
            ("init", "pytorch"),
            ("stt", "base.en"),
            ("stt", "small"),
        ]
    finally:
        manager.shutdown()

    # Initialization errors must never silently fall back from broken ONNX to PyTorch
    class BrokenONNX:
        def __init__(self, **_kwargs) -> None:
            raise FileNotFoundError("Missing onnx weights")

    monkeypatch.setattr("backend.services.model_manager.ONNXTTSProvider", BrokenONNX)
    broken_mgr = ModelManager(Settings(TTS_RUNTIME="onnx"))
    try:
        with pytest.raises(ModelInitializationError):
            broken_mgr.get_tts("onnx")
        assert broken_mgr._tts_state == "failed"
    finally:
        broken_mgr.shutdown()


def test_vocabulary_hints_normalization_hotwords_and_hallucination_guard() -> None:
    """Verify vocabulary normalization, hotwords forwarding, and noise rejection."""
    assert normalize_vocabulary_hints(None) is None
    assert normalize_vocabulary_hints("  , \n  ") is None
    assert normalize_vocabulary_hints("Yash Goel\nBengaluru; OmniPlay") == "Yash Goel, Bengaluru, OmniPlay"

    with pytest.raises(ValueError):
        normalize_vocabulary_hints("x\x00y")

    with pytest.raises(ValueError):
        normalize_vocabulary_hints("a" * (MAX_VOCABULARY_HINTS_CHARS + 1))

    captured_kwargs: list[dict] = []
    fake_stt = STTProvider.__new__(STTProvider)
    fake_stt.model_size = "base.en"
    fake_stt.default_language = "en"
    fake_stt.beam_size = 1

    class _RecordingModel:
        def transcribe(self, _audio, **kwargs):
            captured_kwargs.append(kwargs)
            return iter([
                SimpleNamespace(text="OmniPlay voice check.", no_speech_prob=0.05, avg_logprob=-0.2, compression_ratio=1.1),
            ]), SimpleNamespace(duration=1.2, language="en")

    fake_stt.model = _RecordingModel()
    out = fake_stt.transcribe(
        np.full(16000, 0.1, dtype=np.float32),
        language="en",
        beam_size=3,
        vocabulary_hints="OmniPlay, FastAPI",
    )
    assert out["text"] == "OmniPlay voice check."
    assert captured_kwargs[0]["beam_size"] == 3
    assert captured_kwargs[0]["hotwords"] == "OmniPlay, FastAPI"
    assert is_hallucinated_transcript("HMMMMMM") is True
    assert is_hallucinated_transcript("Yes.") is False


def test_websocket_audio_uses_snapshot_beam_vocab_and_runtime(phase4_env) -> None:
    """Verify WebSocket turn forwards snapshot beam_size, vocabulary_hints, and TTS runtime."""
    client: TestClient = phase4_env["client"]
    recorded_stt: list[dict] = []
    recorded_tts_runtimes: list[str] = []

    class CapturingSTT:
        model_size = "small"

        def transcribe(self, audio, *, language="en", sample_rate=16000, beam_size=None, vocabulary_hints=None):
            recorded_stt.append({
                "len": len(audio),
                "language": language,
                "beam_size": beam_size,
                "vocabulary_hints": vocabulary_hints,
            })
            return {
                "text": "Hello from Bengaluru.",
                "language": language,
                "audio_duration_seconds": round(len(audio) / sample_rate, 4),
                "preprocess_time_seconds": 0.001,
                "infer_time_seconds": 0.02,
                "processing_time_seconds": 0.021,
                "model": self.model_size,
            }

    manager = ModelManager(Settings(PRELOAD_MODELS_ON_STARTUP=False, VAD_SILENCE_MS=500))
    manager._vad = ScriptedVADProvider()
    manager._vad_state = "ready"
    manager._stt = CapturingSTT()
    manager._stt_state = "ready"
    manager._llm = MemoryAwareMockLLM()

    orig_get_tts = manager.get_tts

    def tracked_get_tts(runtime: str | None = None):
        recorded_tts_runtimes.append(runtime or manager.settings.TTS_RUNTIME)
        return orig_get_tts(runtime)

    manager._tts = MockTTS()
    manager._tts_state = "ready"
    manager.get_tts = tracked_get_tts  # type: ignore[method-assign]

    app.state.model_manager = manager
    app.state.session_lock_manager = SessionLockManager()
    app.state.ws_manager = WebSocketManager()

    try:
        agent_resp = client.post(
            "/api/v1/agents",
            json={
                "name": "WS HighAcc Agent",
                "system_prompt": "You are Ava, helpful voice assistant.",
                "model_profile": "high_accuracy",
                "vocabulary_hints": "Bengaluru, OmniPlay",
            },
        )
        assert agent_resp.status_code == 201
        sess_resp = client.post("/api/v1/sessions", json={"agent_id": agent_resp.json()["id"]})
        assert sess_resp.status_code == 201
        sess_id = sess_resp.json()["id"]

        with client.websocket_connect(f"/ws/voice/{sess_id}") as ws:
            ws.send_json({"type": "auth", "ticket": get_ws_ticket(client, sess_id)})
            assert ws.receive_json()["type"] == "ready"
            assert ws.receive_json()["type"] == "listening"
            speech_frame = np.full(512, 0.2, dtype=np.float32)
            pcm_speech = (np.clip(speech_frame, -1.0, 1.0) * 32767.0).astype("<i2").tobytes()
            pcm_silence = np.zeros(512, dtype="<i2").tobytes()
            for _ in range(3):
                ws.send_bytes(pcm_speech)
            for _ in range(3):
                ws.send_bytes(pcm_silence)

            audio_bytes = 0
            while True:
                msg = ws.receive()
                if msg.get("bytes") is not None:
                    audio_bytes += len(msg["bytes"])
                elif msg.get("text") is not None:
                    import json

                    ev = json.loads(msg["text"])
                    if ev["type"] == "turn_completed":
                        break

            assert audio_bytes > 0
            assert recorded_stt[0]["beam_size"] == 3
            assert recorded_stt[0]["vocabulary_hints"] == "Bengaluru, OmniPlay"
            assert recorded_tts_runtimes[0] == "onnx"
    finally:
        manager.shutdown()
