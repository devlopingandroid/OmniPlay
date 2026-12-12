"""Automated tests for stateful multi-turn chat, streaming, voice, and concurrency."""

from concurrent.futures import ThreadPoolExecutor
import io
from pathlib import Path
import threading
import time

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
from backend.services.session_service import SessionLockManager, get_session_lock_manager
from tests.conftest import authenticate_client

PROJECT_ROOT = Path(__file__).resolve().parent.parent
ALEMBIC_INI_PATH = PROJECT_ROOT / "alembic.ini"


def _make_wav_bytes(duration_seconds: float = 0.4, sample_rate: int = 16000) -> bytes:
    samples = np.zeros(int(duration_seconds * sample_rate), dtype=np.float32)
    buf = io.BytesIO()
    sf.write(buf, samples, sample_rate, format="WAV", subtype="PCM_16")
    return buf.getvalue()


class MemoryAwareMockLLM:
    """Stateless mock LLM that recalls user names from passed messages."""

    def __init__(self) -> None:
        self.calls: list[dict] = []
        self.delay: float = 0.0
        self.fail: bool = False
        self.interrupt_mid_stream: bool = False
        self._lock = threading.Lock()

    def _build_reply(self, msgs: list[dict[str, str]]) -> str:
        # Look through conversation history for "My name is X"
        remembered_name = None
        for m in msgs:
            if m["role"] == "user" and "my name is " in m["content"].lower():
                remembered_name = m["content"].split("is ")[-1].strip(".!? ")
        last_user = msgs[-1]["content"]
        if "what is my name" in last_user.lower():
            if remembered_name:
                return f"Your name is {remembered_name}."
            return "I do not know your name yet."
        return f"Ack ({msgs[0]['content'][:12]}): {last_user}"

    def stream_stateless(
        self,
        *,
        system_prompt=None,
        user_message=None,
        messages=None,
        model=None,
        temperature=0.3,
        max_tokens=60,
        context_size=None,
        timeout=None,
    ):
        req_msgs = list(messages) if messages is not None else [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_message},
        ]
        with self._lock:
            self.calls.append(
                {
                    "messages": req_msgs,
                    "model": model,
                    "temperature": temperature,
                    "max_tokens": max_tokens,
                }
            )
        if self.delay:
            time.sleep(self.delay)
        if self.fail:
            raise httpx.ConnectError("Mock Ollama down")

        reply = self._build_reply(req_msgs)
        words = reply.split(" ")
        for idx, word in enumerate(words):
            if self.interrupt_mid_stream and idx == 1:
                raise RuntimeError("Simulated stream interruption")
            chunk = word if idx == 0 else f" {word}"
            yield {"type": "token", "content": chunk}

        yield {
            "type": "done",
            "content": reply,
            "model": model or "qwen3:1.7b",
            "metrics": {
                "ttft_seconds": 0.02,
                "total_latency_seconds": 0.05,
                "tokens": len(words),
            },
        }

    def generate_stateless(self, **kwargs):
        text = ""
        metrics = {}
        for event in self.stream_stateless(**kwargs):
            if event["type"] == "done":
                text = event["content"]
                metrics = event["metrics"]
        return text, metrics

    def check_health(self, *, model=None, timeout=2.0):
        return {
            "reachable": not self.fail,
            "configured_model": model,
            "installed": True,
            "loaded": True,
        }

    def close(self) -> None:
        pass


class MockSTT:
    def __init__(self, text: str = "What is my name?") -> None:
        self.text = text

    def transcribe(self, audio, *, language=None, sample_rate=16000):
        return {
            "text": self.text,
            "language": language or "en",
            "audio_duration_seconds": round(len(audio) / sample_rate, 4),
            "processing_time_seconds": 0.03,
            "model": "small",
        }


class MockTTS:
    sample_rate = 24000

    def __init__(self) -> None:
        self.calls: list[dict] = []

    def warmup(self) -> None:
        pass

    def synthesize_pcm(self, text: str, *, voice=None, speed=None):
        self.calls.append({"text": text, "voice": voice})
        return np.zeros(int(0.2 * self.sample_rate), dtype=np.float32), {
            "first_audio_latency_seconds": 0.01,
            "processing_time_seconds": 0.02,
            "audio_duration_seconds": 0.2,
            "sample_rate": self.sample_rate,
        }


@pytest.fixture()
def conv_env(tmp_path: Path):
    """Provide isolated SQLite DB, TestClient, and mocked AI providers."""
    db_file = tmp_path / "test_conversation.db"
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
        MAX_CONCURRENT_INFERENCE=2,
        INFERENCE_ACQUIRE_TIMEOUT_SECONDS=0.05,
        LLM_REQUEST_TIMEOUT_SECONDS=2.0,
        STT_TIMEOUT_SECONDS=2.0,
        TTS_TIMEOUT_SECONDS=2.0,
    )
    manager = ModelManager(settings)
    lock_manager = SessionLockManager()
    mock_llm = MemoryAwareMockLLM()
    mock_stt = MockSTT()
    mock_tts = MockTTS()

    manager._llm = mock_llm  # type: ignore[assignment]
    manager._stt = mock_stt  # type: ignore[assignment]
    manager._stt_state = "ready"
    manager._tts = mock_tts  # type: ignore[assignment]
    manager._tts_state = "ready"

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
    app.dependency_overrides[get_session_lock_manager] = lambda: lock_manager

    try:
        with TestClient(app) as client:
            authenticate_client(client, testing_session_local)
            yield {
                "client": client,
                "db_url": database_url,
                "engine": engine,
                "session_factory": testing_session_local,
                "manager": manager,
                "lock_manager": lock_manager,
                "llm": mock_llm,
                "stt": mock_stt,
                "tts": mock_tts,
            }
    finally:
        app.dependency_overrides.clear()
        manager.shutdown()
        engine.dispose()


def _create_agent(client: TestClient, **overrides) -> dict:
    payload = {
        "name": "Memory Agent",
        "system_prompt": "PROMPT_ONE: Be concise.",
        "voice": "af_heart",
        "temperature": 0.3,
        "max_tokens": 60,
        **overrides,
    }
    resp = client.post("/api/v1/agents", json=payload)
    assert resp.status_code == 201, resp.text
    return resp.json()


def test_stateful_chat_memory_and_cross_session_and_agent_isolation(conv_env) -> None:
    """Verify multi-turn recall, cross-session isolation, and cross-agent isolation."""
    client: TestClient = conv_env["client"]
    mock_llm: MemoryAwareMockLLM = conv_env["llm"]

    agent_a = _create_agent(client, name="Agent A", system_prompt="AGENT_A_SYS")
    agent_b = _create_agent(client, name="Agent B", system_prompt="AGENT_B_SYS")

    sess_a1 = client.post("/api/v1/sessions", json={"agent_id": agent_a["id"]}).json()["id"]
    sess_a2 = client.post("/api/v1/sessions", json={"agent_id": agent_a["id"]}).json()["id"]
    sess_b1 = client.post("/api/v1/sessions", json={"agent_id": agent_b["id"]}).json()["id"]

    # Turn 1 in Session A1
    r1 = client.post(f"/api/v1/sessions/{sess_a1}/chat", json={"message": "My name is Yash."})
    assert r1.status_code == 200
    assert r1.json()["session_id"] == sess_a1

    # Turn 1 in Session A2 (same agent, different session)
    r2 = client.post(f"/api/v1/sessions/{sess_a2}/chat", json={"message": "My name is Alex."})
    assert r2.status_code == 200

    # Turn 1 in Session B1 (different agent)
    r3 = client.post(f"/api/v1/sessions/{sess_b1}/chat", json={"message": "Hello there."})
    assert r3.status_code == 200

    # Turn 2 in Session A1 recalls Yash, not Alex
    recall_a1 = client.post(
        f"/api/v1/sessions/{sess_a1}/chat",
        json={"message": "What is my name?"},
    )
    assert recall_a1.status_code == 200
    assert recall_a1.json()["response"] == "Your name is Yash."
    assert recall_a1.json()["context"]["included_history_messages"] == 2

    # Turn 2 in Session A2 recalls Alex, not Yash
    recall_a2 = client.post(
        f"/api/v1/sessions/{sess_a2}/chat",
        json={"message": "What is my name?"},
    )
    assert recall_a2.status_code == 200
    assert recall_a2.json()["response"] == "Your name is Alex."

    # Turn 2 in Session B1 knows neither Yash nor Alex
    recall_b1 = client.post(
        f"/api/v1/sessions/{sess_b1}/chat",
        json={"message": "What is my name?"},
    )
    assert recall_b1.status_code == 200
    assert recall_b1.json()["response"] == "I do not know your name yet."
    assert mock_llm.calls[-1]["messages"][0]["content"] == "AGENT_B_SYS"

    # Persisted history verification
    hist_a1 = client.get(f"/api/v1/sessions/{sess_a1}/messages").json()
    assert hist_a1["total"] == 4
    assert [m["role"] for m in hist_a1["items"]] == [
        "user",
        "assistant",
        "user",
        "assistant",
    ]


def test_agent_snapshot_used_when_agent_modified_mid_session(conv_env) -> None:
    """Verify session chat still uses original snapshot prompt after agent edit."""
    client: TestClient = conv_env["client"]
    mock_llm: MemoryAwareMockLLM = conv_env["llm"]

    agent = _create_agent(client, system_prompt="ORIGINAL_SNAPSHOT_SYS")
    sess_id = client.post("/api/v1/sessions", json={"agent_id": agent["id"]}).json()["id"]

    client.patch(
        f"/api/v1/agents/{agent['id']}",
        json={"system_prompt": "UPDATED_AGENT_SYS"},
    )

    resp = client.post(f"/api/v1/sessions/{sess_id}/chat", json={"message": "Check prompt"})
    assert resp.status_code == 200
    assert mock_llm.calls[-1]["messages"][0]["content"] == "ORIGINAL_SNAPSHOT_SYS"


def test_stateful_streaming_completion_and_interruption(conv_env) -> None:
    """Verify SSE completion persists turn once and interruption persists nothing."""
    client: TestClient = conv_env["client"]
    mock_llm: MemoryAwareMockLLM = conv_env["llm"]

    agent = _create_agent(client)
    sess_id = client.post("/api/v1/sessions", json={"agent_id": agent["id"]}).json()["id"]

    with client.stream(
        "POST",
        f"/api/v1/sessions/{sess_id}/chat/stream",
        json={"message": "My name is Yash."},
    ) as resp:
        assert resp.status_code == 200
        body = "".join(resp.iter_text())

    assert "event: start" in body
    assert "event: delta" in body
    assert "event: done" in body

    hist = client.get(f"/api/v1/sessions/{sess_id}/messages").json()
    assert hist["total"] == 2

    # Interruption mid-stream must NOT persist incomplete turn
    mock_llm.interrupt_mid_stream = True
    with client.stream(
        "POST",
        f"/api/v1/sessions/{sess_id}/chat/stream",
        json={"message": "Incomplete turn"},
    ) as err_resp:
        assert err_resp.status_code == 200
        err_body = "".join(err_resp.iter_text())

    assert "event: error" in err_body
    hist_after_err = client.get(f"/api/v1/sessions/{sess_id}/messages").json()
    assert hist_after_err["total"] == 2
    assert conv_env["lock_manager"].active_lock_count == 0


def test_stateful_voice_turn_persists_transcript_and_reply(conv_env) -> None:
    """Verify /sessions/{id}/voice uses session history, agent voice, and persists turns."""
    client: TestClient = conv_env["client"]
    mock_stt: MockSTT = conv_env["stt"]
    mock_tts: MockTTS = conv_env["tts"]

    agent = _create_agent(client, voice="bf_emma")
    sess_id = client.post("/api/v1/sessions", json={"agent_id": agent["id"]}).json()["id"]

    # First text turn introduces user's name
    assert (
        client.post(
            f"/api/v1/sessions/{sess_id}/chat",
            json={"message": "My name is Yash."},
        ).status_code
        == 200
    )

    # Voice turn asks "What is my name?" -> should recall Yash and speak via bf_emma
    mock_stt.text = "What is my name?"
    wav_bytes = _make_wav_bytes()
    voice_resp = client.post(
        f"/api/v1/sessions/{sess_id}/voice",
        files={"audio": ("ask.wav", wav_bytes, "audio/wav")},
    )
    assert voice_resp.status_code == 200
    assert voice_resp.headers["content-type"].startswith("audio/wav")
    assert voice_resp.headers["x-session-id"] == sess_id
    assert voice_resp.headers["x-agent-id"] == agent["id"]
    assert mock_tts.calls[-1]["text"] == "Your name is Yash."
    assert mock_tts.calls[-1]["voice"] == "bf_emma"

    hist = client.get(f"/api/v1/sessions/{sess_id}/messages").json()
    assert hist["total"] == 4
    assert hist["items"][2]["content"] == "What is my name?"
    assert hist["items"][3]["content"] == "Your name is Yash."


def test_same_session_concurrency_conflict_and_failure_recovery(conv_env) -> None:
    """Verify overlapping same-session turns return 409 and failures keep session active."""
    client: TestClient = conv_env["client"]
    mock_llm: MemoryAwareMockLLM = conv_env["llm"]

    agent = _create_agent(client)
    sess_id = client.post("/api/v1/sessions", json={"agent_id": agent["id"]}).json()["id"]

    # Simulate slow inference on turn 1 while another turn arrives for the same session
    mock_llm.delay = 0.25

    def call_chat(msg: str):
        return client.post(f"/api/v1/sessions/{sess_id}/chat", json={"message": msg})

    with ThreadPoolExecutor(max_workers=2) as pool:
        f1 = pool.submit(call_chat, "First concurrent")
        time.sleep(0.05)
        f2 = pool.submit(call_chat, "Second overlapping")
        r1, r2 = f1.result(), f2.result()

    statuses = sorted([r1.status_code, r2.status_code])
    assert statuses == [200, 409]
    assert conv_env["lock_manager"].active_lock_count == 0

    # Inference failure leaves session active and persists no partial message
    mock_llm.delay = 0.0
    mock_llm.fail = True
    fail_resp = client.post(f"/api/v1/sessions/{sess_id}/chat", json={"message": "Should fail"})
    assert fail_resp.status_code == 503
    assert client.get(f"/api/v1/sessions/{sess_id}").json()["status"] == "active"

    # Recovery after Ollama returns
    mock_llm.fail = False
    ok_resp = client.post(f"/api/v1/sessions/{sess_id}/chat", json={"message": "Retry succeeds"})
    assert ok_resp.status_code == 200


def test_persistence_across_app_restart_and_swagger_tags(tmp_path: Path) -> None:
    """Verify history persists across separate TestClient lifespans and check Swagger."""
    db_file = tmp_path / "restart_persist.db"
    database_url = f"sqlite:///{db_file}"
    cfg = Config(str(ALEMBIC_INI_PATH))
    cfg.set_main_option("sqlalchemy.url", database_url)
    command.upgrade(cfg, "head")

    engine = create_db_engine(database_url)
    session_factory = sessionmaker(bind=engine, autocommit=False, autoflush=False)

    def make_manager() -> ModelManager:
        mgr = ModelManager(Settings(DATABASE_URL=database_url))
        mgr._llm = MemoryAwareMockLLM()  # type: ignore[assignment]
        return mgr

    def override_get_db():
        db = session_factory()
        try:
            yield db
        finally:
            db.close()

    # Boot 1: create agent, session, and turn 1
    mgr1 = make_manager()
    app.dependency_overrides[get_db] = override_get_db
    app.dependency_overrides[get_model_manager] = lambda: mgr1
    try:
        with TestClient(app) as client1:
            authenticate_client(
                client1,
                session_factory,
                email="persist-owner@example.com",
                password="PersistPass123!",
            )
            agent = _create_agent(client1)
            sess_id = client1.post("/api/v1/sessions", json={"agent_id": agent["id"]}).json()["id"]
            r1 = client1.post(
                f"/api/v1/sessions/{sess_id}/chat",
                json={"message": "My name is Yash."},
            )
            assert r1.status_code == 200
    finally:
        mgr1.shutdown()

    # Boot 2 (simulated restart with fresh ModelManager + TestClient): login and recall Yash!
    mgr2 = make_manager()
    app.dependency_overrides[get_model_manager] = lambda: mgr2
    try:
        with TestClient(app) as client2:
            login2 = client2.post(
                "/api/v1/auth/login",
                json={"email": "persist-owner@example.com", "password": "PersistPass123!"},
            )
            assert login2.status_code == 200
            client2.headers.update({"Authorization": f"Bearer {login2.json()['access_token']}"})
            r2 = client2.post(
                f"/api/v1/sessions/{sess_id}/chat",
                json={"message": "What is my name?"},
            )
            assert r2.status_code == 200
            assert r2.json()["response"] == "Your name is Yash."

            # Existing stateless endpoint remains operational
            stateless = client2.post(
                "/api/v1/chat",
                json={"agent_id": agent["id"], "message": "Stateless ping"},
            )
            assert stateless.status_code == 200

            openapi = client2.get("/openapi.json").json()
            assert "Sessions" in openapi["paths"]["/api/v1/sessions"]["post"]["tags"]
            assert (
                "Sessions"
                in openapi["paths"]["/api/v1/sessions/{session_id}/chat"]["post"]["tags"]
            )
    finally:
        app.dependency_overrides.clear()
        mgr2.shutdown()
        engine.dispose()
