"""Mocked end-to-end API tests for Phase 4.4 inference routes."""

import io
from pathlib import Path
import threading
import time
import uuid

from alembic import command
from alembic.config import Config
from fastapi.testclient import TestClient
import httpx
import numpy as np
import pytest
import soundfile as sf
from sqlalchemy.orm import sessionmaker

from backend.core.config import Settings
from backend.core.database import create_db_engine, get_db
from backend.main import app
from backend.services.model_manager import ModelManager, get_model_manager
from tests.conftest import authenticate_client

PROJECT_ROOT = Path(__file__).resolve().parent.parent
ALEMBIC_INI_PATH = PROJECT_ROOT / "alembic.ini"


def _make_wav_bytes(
    *,
    duration_seconds: float = 0.5,
    sample_rate: int = 16000,
    freq_hz: float = 440.0,
) -> bytes:
    """Generate an in-memory valid PCM-16 WAV sine wave for deterministic tests."""
    num_samples = int(duration_seconds * sample_rate)
    t = np.linspace(0.0, duration_seconds, num=num_samples, endpoint=False)
    waveform = (0.2 * np.sin(2.0 * np.pi * freq_hz * t)).astype(np.float32)
    buf = io.BytesIO()
    sf.write(buf, waveform, sample_rate, format="WAV", subtype="PCM_16")
    return buf.getvalue()


class MockSTTProvider:
    def __init__(self, text: str = "Hello, my name is Yash.", delay: float = 0.0) -> None:
        self.text = text
        self.delay = delay
        self.calls: list[dict] = []

    def transcribe(self, audio, *, language=None, sample_rate=16000):
        if self.delay:
            time.sleep(self.delay)
        self.calls.append({"len": len(audio), "language": language})
        return {
            "text": self.text,
            "language": language or "en",
            "audio_duration_seconds": round(len(audio) / sample_rate, 4),
            "processing_time_seconds": 0.05,
            "model": "small",
        }


class MockTTSProvider:
    sample_rate = 24000

    def __init__(self, delay: float = 0.0) -> None:
        self.delay = delay
        self.calls: list[dict] = []

    def warmup(self) -> None:
        pass

    def synthesize_pcm(self, text: str, *, voice=None, speed=None):
        if self.delay:
            time.sleep(self.delay)
        self.calls.append({"text": text, "voice": voice, "speed": speed})
        samples = np.zeros(int(0.25 * self.sample_rate), dtype=np.float32)
        return samples, {
            "first_audio_latency_seconds": 0.02,
            "processing_time_seconds": 0.04,
            "audio_duration_seconds": 0.25,
            "sample_rate": self.sample_rate,
        }


class MockLLMProvider:
    def __init__(self, *, delay: float = 0.0, fail: bool = False) -> None:
        self.delay = delay
        self.fail = fail
        self.calls: list[dict] = []
        self._lock = threading.Lock()
        self.messages = [{"role": "system", "content": "HARDCODED_AVA"}]
        self.metrics = {"untouched": True}

    def generate_stateless(
        self,
        *,
        system_prompt: str,
        user_message: str,
        model=None,
        temperature: float = 0.3,
        max_tokens: int = 60,
        context_size=None,
        timeout=None,
    ):
        if self.delay:
            time.sleep(self.delay)
        if self.fail:
            raise httpx.ConnectError("Ollama down")
        with self._lock:
            self.calls.append(
                {
                    "system_prompt": system_prompt,
                    "user_message": user_message,
                    "model": model,
                    "temperature": temperature,
                    "max_tokens": max_tokens,
                    "timeout": timeout,
                }
            )
        reply = f"[{system_prompt[:18]}] reply to: {user_message}"
        return reply, {
            "ttft_seconds": 0.05,
            "total_latency_seconds": 0.12,
            "tokens": 12,
        }

    def stream_stateless(
        self,
        *,
        system_prompt: str,
        user_message: str,
        model=None,
        temperature: float = 0.3,
        max_tokens: int = 60,
        context_size=None,
        timeout=None,
    ):
        if self.fail:
            raise httpx.ConnectError("Ollama stream down")
        tokens = ["Hello ", "from ", "stream!"]
        for tok in tokens:
            yield {"type": "token", "content": tok}
        yield {
            "type": "done",
            "content": "".join(tokens),
            "model": model or "qwen3:1.7b",
            "metrics": {
                "ttft_seconds": 0.02,
                "total_latency_seconds": 0.08,
                "tokens": 3,
            },
        }

    def check_health(self, *, model=None, timeout=2.0):
        if self.fail:
            raise httpx.ConnectError("Ollama unreachable")
        return {
            "reachable": True,
            "configured_model": model,
            "installed": True,
            "loaded": True,
        }

    def close(self) -> None:
        pass


@pytest.fixture()
def inference_env(tmp_path: Path):
    """Set up an isolated SQLite DB, TestClient, and controllable ModelManager."""
    db_file = tmp_path / "test_inference.db"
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

    settings = Settings(
        DATABASE_URL=database_url,
        MAX_UPLOAD_AUDIO_BYTES=1024 * 1024,
        MAX_AUDIO_DURATION_SECONDS=5.0,
        MAX_CONCURRENT_INFERENCE=2,
        INFERENCE_ACQUIRE_TIMEOUT_SECONDS=0.05,
        LLM_REQUEST_TIMEOUT_SECONDS=2.0,
        STT_TIMEOUT_SECONDS=2.0,
        TTS_TIMEOUT_SECONDS=2.0,
    )
    manager = ModelManager(settings)
    mock_stt = MockSTTProvider()
    mock_tts = MockTTSProvider()
    mock_llm = MockLLMProvider()

    manager._stt = mock_stt  # type: ignore[assignment]
    manager._stt_state = "ready"
    manager._tts = mock_tts  # type: ignore[assignment]
    manager._tts_state = "ready"
    manager._llm = mock_llm  # type: ignore[assignment]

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
    app.dependency_overrides[get_model_manager] = lambda: manager

    try:
        with TestClient(app) as client:
            authenticate_client(client, testing_session_local)
            yield {
                "client": client,
                "manager": manager,
                "stt": mock_stt,
                "tts": mock_tts,
                "llm": mock_llm,
                "session_factory": testing_session_local,
            }
    finally:
        app.dependency_overrides.clear()
        manager.shutdown()
        engine.dispose()


def _create_agent(client: TestClient, **overrides) -> dict:
    payload = {
        "name": "Technical Interviewer",
        "system_prompt": "Ask concise systems design questions.",
        "llm_model": "qwen3:1.7b",
        "stt_model": "small",
        "tts_model": "hexgrad/Kokoro-82M",
        "voice": "af_heart",
        "language": "en",
        "temperature": 0.4,
        "max_tokens": 90,
        **overrides,
    }
    resp = client.post("/api/v1/agents", json=payload)
    assert resp.status_code == 201, resp.text
    return resp.json()


def test_stt_endpoint_success_and_validation(inference_env) -> None:
    """Verify STT success, invalid/corrupt audio, oversized upload, and duration limits."""
    client: TestClient = inference_env["client"]
    manager: ModelManager = inference_env["manager"]

    valid_wav = _make_wav_bytes(duration_seconds=0.5)
    resp = client.post(
        "/api/v1/stt",
        files={"audio": ("sample.wav", valid_wav, "audio/wav")},
        data={"language": "en"},
    )
    assert resp.status_code == 200
    body = resp.json()
    assert body["text"] == "Hello, my name is Yash."
    assert body["language"] == "en"
    assert body["audio_duration_seconds"] == pytest.approx(0.5, abs=0.01)
    assert body["model"] == "small"

    # Corrupt/non-WAV upload (even with .wav filename) -> 422
    corrupt = client.post(
        "/api/v1/stt",
        files={"audio": ("fake.wav", b"not-a-real-wav-file", "audio/wav")},
    )
    assert corrupt.status_code == 422

    # Empty upload -> 422
    empty = client.post(
        "/api/v1/stt",
        files={"audio": ("empty.wav", b"", "audio/wav")},
    )
    assert empty.status_code == 422

    # Unsupported language -> 422
    bad_lang = client.post(
        "/api/v1/stt",
        files={"audio": ("sample.wav", valid_wav, "audio/wav")},
        data={"language": "xx-invalid"},
    )
    assert bad_lang.status_code == 422

    # Duration limit exceeded (>5.0s configured in fixture) -> 422
    long_wav = _make_wav_bytes(duration_seconds=6.0)
    too_long = client.post(
        "/api/v1/stt",
        files={"audio": ("long.wav", long_wav, "audio/wav")},
    )
    assert too_long.status_code == 422

    # Oversized upload (> MAX_UPLOAD_AUDIO_BYTES) -> 413
    oversized = b"RIFF" + b"\x00" * (manager.settings.MAX_UPLOAD_AUDIO_BYTES + 128)
    too_big = client.post(
        "/api/v1/stt",
        files={"audio": ("huge.wav", oversized, "audio/wav")},
    )
    assert too_big.status_code == 413


def test_tts_endpoint_validation_and_wav_output(inference_env) -> None:
    """Verify TTS input validation, voice checks, WAV headers, and audio/wav body."""
    client: TestClient = inference_env["client"]

    resp = client.post(
        "/api/v1/tts",
        json={
            "text": "Welcome to our Voice AI Platform.",
            "voice": "af_bella",
            "speed": 1.1,
        },
    )
    assert resp.status_code == 200
    assert resp.headers["content-type"].startswith("audio/wav")
    assert resp.headers["x-audio-sample-rate"] == "24000"
    assert resp.headers["x-tts-voice"] == "af_bella"
    assert "x-tts-processing-time-seconds" in resp.headers

    decoded, sr = sf.read(io.BytesIO(resp.content), dtype="float32")
    assert sr == 24000
    assert len(decoded) > 0

    # Validation rejections -> 422
    assert client.post("/api/v1/tts", json={"text": "   "}).status_code == 422
    assert client.post("/api/v1/tts", json={"text": "Hi", "voice": "bad_voice"}).status_code == 422
    assert client.post("/api/v1/tts", json={"text": "Hi", "speed": 5.0}).status_code == 422


def test_chat_endpoint_agent_config_isolation_and_errors(inference_env) -> None:
    """Verify chat applies agent DB config, isolates state, and rejects bad agents."""
    client: TestClient = inference_env["client"]
    mock_llm: MockLLMProvider = inference_env["llm"]

    agent_a = _create_agent(
        client,
        name="Agent A",
        system_prompt="AGENT_A_PROMPT: Always act as interviewer.",
        temperature=0.2,
        max_tokens=45,
    )
    agent_b = _create_agent(
        client,
        name="Agent B",
        system_prompt="AGENT_B_PROMPT: Act as friendly travel guide.",
        temperature=0.8,
        max_tokens=110,
    )

    resp_a = client.post(
        "/api/v1/chat",
        json={"agent_id": agent_a["id"], "message": "Start my technical interview."},
    )
    assert resp_a.status_code == 200
    data_a = resp_a.json()
    assert data_a["agent_id"] == agent_a["id"]
    assert data_a["model"] == "qwen3:1.7b"
    assert "AGENT_A_PROMPT" in data_a["response"]
    assert data_a["metrics"]["ttft_seconds"] >= 0
    assert data_a["metrics"]["total_latency_seconds"] >= 0

    resp_b = client.post(
        "/api/v1/chat",
        json={"agent_id": agent_b["id"], "message": "Plan a trip."},
    )
    assert resp_b.status_code == 200
    assert "AGENT_B_PROMPT" in resp_b.json()["response"]

    # Shared provider's terminal memory must remain completely isolated/untouched
    assert mock_llm.messages == [{"role": "system", "content": "HARDCODED_AVA"}]
    assert mock_llm.metrics == {"untouched": True}
    assert mock_llm.calls[0]["temperature"] == pytest.approx(0.2)
    assert mock_llm.calls[0]["max_tokens"] == 45
    assert mock_llm.calls[1]["temperature"] == pytest.approx(0.8)
    assert mock_llm.calls[1]["max_tokens"] == 110

    # Concurrent requests stay isolated across agents
    from concurrent.futures import ThreadPoolExecutor

    def send_chat(agent_id: str, msg: str):
        return client.post("/api/v1/chat", json={"agent_id": agent_id, "message": msg})

    with ThreadPoolExecutor(max_workers=2) as pool:
        f1 = pool.submit(send_chat, agent_a["id"], "Concurrent A")
        f2 = pool.submit(send_chat, agent_b["id"], "Concurrent B")
        r1, r2 = f1.result(), f2.result()

    assert r1.status_code == 200 and "AGENT_A_PROMPT" in r1.json()["response"]
    assert r2.status_code == 200 and "AGENT_B_PROMPT" in r2.json()["response"]

    # Unknown agent -> 404; inactive agent -> 422; invalid input -> 422
    assert (
        client.post(
            "/api/v1/chat",
            json={"agent_id": str(uuid.uuid4()), "message": "Hi"},
        ).status_code
        == 404
    )
    client.delete(f"/api/v1/agents/{agent_b['id']}")
    assert (
        client.post(
            "/api/v1/chat",
            json={"agent_id": agent_b["id"], "message": "Hi"},
        ).status_code
        == 422
    )
    assert (
        client.post(
            "/api/v1/chat",
            json={"agent_id": agent_a["id"], "message": "   "},
        ).status_code
        == 422
    )


def test_chat_stream_sse_events_and_error_event(inference_env) -> None:
    """Verify SSE incremental token streaming, done event, and error event."""
    client: TestClient = inference_env["client"]
    mock_llm: MockLLMProvider = inference_env["llm"]
    agent = _create_agent(client, name="Streamer")

    with client.stream(
        "POST",
        "/api/v1/chat/stream",
        json={"agent_id": agent["id"], "message": "Stream please."},
    ) as resp:
        assert resp.status_code == 200
        assert resp.headers["content-type"].startswith("text/event-stream")
        body = "".join(resp.iter_text())

    assert "event: start" in body
    assert "event: delta" in body
    assert "event: done" in body
    assert "Hello " in body and "stream!" in body

    # Upstream Ollama failure during streaming emits explicit SSE error event
    mock_llm.fail = True
    with client.stream(
        "POST",
        "/api/v1/chat/stream",
        json={"agent_id": agent["id"], "message": "Fail stream."},
    ) as err_resp:
        assert err_resp.status_code == 200
        err_body = "".join(err_resp.iter_text())
    assert "event: error" in err_body
    assert "Ollama stream down" not in err_body


def test_voice_to_voice_pipeline_and_empty_transcription(inference_env) -> None:
    """Verify POST /api/v1/voice full pipeline, headers, and error cases."""
    client: TestClient = inference_env["client"]
    mock_stt: MockSTTProvider = inference_env["stt"]
    mock_llm: MockLLMProvider = inference_env["llm"]
    mock_tts: MockTTSProvider = inference_env["tts"]

    agent = _create_agent(
        client,
        name="Voice Agent",
        system_prompt="VOICE_PROMPT: Be helpful.",
        voice="bf_emma",
    )
    wav_bytes = _make_wav_bytes(duration_seconds=0.5)

    resp = client.post(
        "/api/v1/voice",
        data={"agent_id": agent["id"]},
        files={"audio": ("question.wav", wav_bytes, "audio/wav")},
    )
    assert resp.status_code == 200
    assert resp.headers["content-type"].startswith("audio/wav")
    assert resp.headers["x-agent-id"] == agent["id"]
    assert resp.headers["x-audio-sample-rate"] == "24000"
    for header in (
        "x-stt-latency-seconds",
        "x-llm-latency-seconds",
        "x-llm-ttft-seconds",
        "x-tts-latency-seconds",
        "x-total-latency-seconds",
        "x-audio-input-duration-seconds",
        "x-audio-output-duration-seconds",
    ):
        assert header in resp.headers

    decoded, sr = sf.read(io.BytesIO(resp.content), dtype="float32")
    assert sr == 24000
    assert len(decoded) > 0
    assert mock_tts.calls[-1]["voice"] == "bf_emma"
    assert "VOICE_PROMPT" in mock_llm.calls[-1]["system_prompt"]

    # Empty transcription rejected with 422
    mock_stt.text = "   "
    empty_stt = client.post(
        "/api/v1/voice",
        data={"agent_id": agent["id"]},
        files={"audio": ("silent.wav", wav_bytes, "audio/wav")},
    )
    assert empty_stt.status_code == 422


def test_service_unavailable_timeout_and_capacity_saturation(
    tmp_path: Path,
) -> None:
    """Verify 503 on unavailable Ollama, 504 on timeout, and 429 on capacity limit."""
    db_file = tmp_path / "test_errors.db"
    database_url = f"sqlite:///{db_file}"
    cfg = Config(str(ALEMBIC_INI_PATH))
    cfg.set_main_option("sqlalchemy.url", database_url)
    command.upgrade(cfg, "head")

    engine = create_db_engine(database_url)
    session_factory = sessionmaker(bind=engine, autocommit=False, autoflush=False)

    settings = Settings(
        DATABASE_URL=database_url,
        MAX_CONCURRENT_INFERENCE=1,
        INFERENCE_ACQUIRE_TIMEOUT_SECONDS=0.01,
        LLM_REQUEST_TIMEOUT_SECONDS=0.05,
        TTS_TIMEOUT_SECONDS=0.05,
    )
    manager = ModelManager(settings)
    mock_llm = MockLLMProvider(fail=True)
    mock_tts = MockTTSProvider()
    manager._llm = mock_llm  # type: ignore[assignment]
    manager._tts = mock_tts  # type: ignore[assignment]
    manager._tts_state = "ready"

    def override_get_db():
        db = session_factory()
        try:
            yield db
        finally:
            db.close()

    app.dependency_overrides[get_db] = override_get_db
    app.dependency_overrides[get_model_manager] = lambda: manager

    try:
        with TestClient(app) as client:
            authenticate_client(client, session_factory)
            agent = _create_agent(client, name="Error Test Agent")

            # 503 when Ollama unreachable
            r503 = client.post(
                "/api/v1/chat",
                json={"agent_id": agent["id"], "message": "Hi"},
            )
            assert r503.status_code == 503

            # 504 when inference exceeds timeout
            mock_llm.fail = False
            mock_llm.delay = 0.2
            r504 = client.post(
                "/api/v1/chat",
                json={"agent_id": agent["id"], "message": "Slow"},
            )
            assert r504.status_code == 504

            # Native worker is still running -> capacity slot must not be released yet (429)
            r429_while_running = client.post(
                "/api/v1/tts",
                json={"text": "Blocked while slow inference finishes."},
            )
            assert r429_while_running.status_code == 429

            # Once the slow worker completes, slot is freed again
            time.sleep(0.25)
            assert manager.try_acquire_inference_slot() is True
            try:
                r429 = client.post(
                    "/api/v1/tts",
                    json={"text": "Blocked by saturation."},
                )
                assert r429.status_code == 429
            finally:
                manager.release_inference_slot()
    finally:
        app.dependency_overrides.clear()
        manager.shutdown()
        engine.dispose()


def test_models_health_and_swagger_tags(inference_env) -> None:
    """Verify /api/v1/health/models, Swagger tags, and Phase 4.1-4.3 compatibility."""
    client: TestClient = inference_env["client"]

    health_models = client.get("/api/v1/health/models")
    assert health_models.status_code == 200
    hm_data = health_models.json()
    assert hm_data["overall_status"] == "ready"
    assert hm_data["ollama"]["reachable"] is True
    assert hm_data["models"]["stt"]["status"] == "ready"
    assert hm_data["models"]["tts"]["status"] == "ready"

    # Existing Phase 4.1 & 4.2 endpoints
    assert client.get("/").status_code == 200
    assert client.get("/api/v1/health").status_code == 200
    assert client.get("/api/v1/health/ready").status_code == 200
    assert client.get("/api/v1/models").status_code == 200
    assert client.get("/api/v1/agents").status_code == 200

    openapi = client.get("/openapi.json").json()
    paths = openapi["paths"]
    assert "Speech-to-Text" in paths["/api/v1/stt"]["post"]["tags"]
    assert "Text-to-Speech" in paths["/api/v1/tts"]["post"]["tags"]
    assert "AI Chat" in paths["/api/v1/chat"]["post"]["tags"]
    assert "AI Chat" in paths["/api/v1/chat/stream"]["post"]["tags"]
    assert "Voice Inference" in paths["/api/v1/voice"]["post"]["tags"]
    assert "Health" in paths["/api/v1/health/models"]["get"]["tags"]
