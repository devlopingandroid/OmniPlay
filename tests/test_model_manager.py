"""Unit and concurrency tests for ModelManager lifecycle and readiness."""

import asyncio
from concurrent.futures import ThreadPoolExecutor
import threading
import time

import httpx
import pytest
import torch

from backend.core.config import Settings
from backend.services.model_manager import (
    InferenceCapacityError,
    InferenceTimeoutError,
    ModelInitializationError,
    ModelManager,
)


def _make_settings(**overrides) -> Settings:
    defaults = {
        "PRELOAD_MODELS_ON_STARTUP": False,
        "WARMUP_MODELS_ON_LOAD": False,
        "PYTORCH_CPU_THREADS": 4,
        "MAX_CONCURRENT_INFERENCE": 1,
        "INFERENCE_ACQUIRE_TIMEOUT_SECONDS": 0.05,
    }
    defaults.update(overrides)
    return Settings(**defaults)


def test_model_manager_initial_state_and_no_eager_load() -> None:
    """Verify ModelManager starts lightweight without loading Whisper or Kokoro."""
    manager = ModelManager(_make_settings())
    try:
        assert manager._stt is None
        assert manager._tts is None
        assert manager._llm is None
        assert manager._stt_state == "not_loaded"
        assert manager._tts_state == "not_loaded"
    finally:
        manager.shutdown()


def test_thread_safe_lazy_loading_and_instance_reuse(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify concurrent get_stt/get_tts calls initialize each provider once."""
    stt_init_count = 0
    tts_init_count = 0
    count_lock = threading.Lock()

    class FakeSTT:
        def __init__(self, **_kwargs) -> None:
            nonlocal stt_init_count
            time.sleep(0.05)
            with count_lock:
                stt_init_count += 1

    class FakeTTS:
        sample_rate = 24000

        def __init__(self, **_kwargs) -> None:
            nonlocal tts_init_count
            time.sleep(0.05)
            with count_lock:
                tts_init_count += 1

        def warmup(self) -> None:
            pass

    monkeypatch.setattr("backend.services.model_manager.STTProvider", FakeSTT)
    monkeypatch.setattr("backend.services.model_manager.TTSProvider", FakeTTS)
    monkeypatch.setattr("backend.services.model_manager.ONNXTTSProvider", FakeTTS)

    # Simulate silero_vad changing torch threads to 1 before lazy load
    torch.set_num_threads(1)
    manager = ModelManager(_make_settings(PYTORCH_CPU_THREADS=4))
    try:
        with ThreadPoolExecutor(max_workers=6) as pool:
            stt_instances = list(pool.map(lambda _: manager.get_stt(), range(6)))
            tts_instances = list(pool.map(lambda _: manager.get_tts(), range(6)))

        assert stt_init_count == 1
        assert tts_init_count == 1
        assert all(inst is stt_instances[0] for inst in stt_instances)
        assert all(inst is tts_instances[0] for inst in tts_instances)
        assert manager._stt_state == "ready"
        assert manager._tts_state == "ready"
        assert torch.get_num_threads() == 4
    finally:
        manager.shutdown()


def test_model_initialization_failure_handling(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify initialization errors transition state to failed with sanitized text."""

    class BrokenSTT:
        def __init__(self, **_kwargs) -> None:
            raise OSError("C:/internal/secret/model.bin missing")

    monkeypatch.setattr("backend.services.model_manager.STTProvider", BrokenSTT)

    manager = ModelManager(_make_settings())
    try:
        with pytest.raises(ModelInitializationError):
            manager.get_stt()

        assert manager._stt is None
        assert manager._stt_state == "failed"
        assert manager._stt_error is not None
        assert "C:/internal/secret" not in manager._stt_error
    finally:
        manager.shutdown()


def test_model_readiness_reporting_distinguishes_installed_vs_loaded(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify health report checks Ollama without loading Whisper or Kokoro."""

    class FakeLLM:
        def __init__(self, **_kwargs) -> None:
            self.closed = False

        def check_health(self, *, model=None, timeout=2.0):
            return {
                "reachable": True,
                "configured_model": model,
                "installed": True,
                "loaded": False,
            }

        def close(self) -> None:
            self.closed = True

    monkeypatch.setattr("backend.services.model_manager.LLMProvider", FakeLLM)

    manager = ModelManager(_make_settings())
    try:
        report = asyncio.run(manager.get_models_health())
        assert report["overall_status"] == "not_ready"
        assert report["ollama"]["reachable"] is True
        assert report["ollama"]["installed"] is True
        assert report["ollama"]["loaded"] is False
        assert report["models"]["llm"]["status"] == "not_loaded"
        assert report["models"]["stt"]["status"] == "not_loaded"
        assert report["models"]["tts"]["status"] == "not_loaded"
        assert manager._stt is None
        assert manager._tts is None
    finally:
        manager.shutdown()


def test_model_readiness_when_ollama_unreachable(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify unreachable Ollama reports unavailable and degraded overall status."""

    class DownLLM:
        def __init__(self, **_kwargs) -> None:
            pass

        def check_health(self, *, model=None, timeout=2.0):
            raise httpx.ConnectError("Connection refused")

        def close(self) -> None:
            pass

    monkeypatch.setattr("backend.services.model_manager.LLMProvider", DownLLM)

    manager = ModelManager(_make_settings())
    try:
        report = asyncio.run(manager.get_models_health())
        assert report["overall_status"] == "degraded"
        assert report["ollama"]["reachable"] is False
        assert report["models"]["llm"]["status"] == "unavailable"
    finally:
        manager.shutdown()


def test_timeout_does_not_prematurely_release_capacity_slot() -> None:
    """Verify semaphore stays occupied until slow native worker finishes."""
    manager = ModelManager(
        _make_settings(
            MAX_CONCURRENT_INFERENCE=1,
            INFERENCE_ACQUIRE_TIMEOUT_SECONDS=0.02,
        )
    )
    release_worker = threading.Event()
    worker_started = threading.Event()

    def slow_native_job() -> str:
        worker_started.set()
        release_worker.wait(timeout=2.0)
        return "done"

    async def exercise() -> None:
        with pytest.raises(InferenceTimeoutError):
            await manager.run_with_capacity(slow_native_job, timeout=0.05)

        assert worker_started.is_set()
        # Native worker is still running -> second call must get InferenceCapacityError
        with pytest.raises(InferenceCapacityError):
            await manager.run_with_capacity(lambda: "fast", timeout=1.0)

        release_worker.set()
        # Give worker thread a moment to release permit in its finally block
        await asyncio.sleep(0.1)
        result = await manager.run_with_capacity(lambda: "ok", timeout=1.0)
        assert result == "ok"

    try:
        asyncio.run(exercise())
    finally:
        release_worker.set()
        manager.shutdown()


def test_shutdown_releases_resources(monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify shutdown closes LLM HTTP client and resets managed provider states."""
    closed_flag = False

    class FakeLLM:
        def __init__(self, **_kwargs) -> None:
            pass

        def close(self) -> None:
            nonlocal closed_flag
            closed_flag = True

    monkeypatch.setattr("backend.services.model_manager.LLMProvider", FakeLLM)

    manager = ModelManager(_make_settings())
    llm = manager.get_llm()
    assert llm is manager.get_llm()
    manager.shutdown()

    assert closed_flag is True
    assert manager._llm is None
    assert manager._stt_state == "not_loaded"
    assert manager._tts_state == "not_loaded"


def test_warmup_all_initializes_and_reuses_singletons_with_timings(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify warmup_all initializes each provider once, warms up all stages, and records timings."""
    counts = {"vad": 0, "stt": 0, "tts": 0, "llm_warm": 0}

    class FakeVAD:
        def __init__(self, **_kwargs) -> None:
            counts["vad"] += 1

        def warmup(self) -> float:
            return 0.01

    class FakeSTT:
        def __init__(self, **_kwargs) -> None:
            counts["stt"] += 1

        def warmup(self) -> float:
            return 0.02

    class FakeTTS:
        sample_rate = 24000

        def __init__(self, **_kwargs) -> None:
            counts["tts"] += 1

        def warmup(self) -> float:
            return 0.03

    class FakeLLM:
        def __init__(self, **_kwargs) -> None:
            pass

        def warmup(self) -> float:
            counts["llm_warm"] += 1
            return 0.04

        def check_health(self, *, model=None, timeout=2.0):
            return {
                "reachable": True,
                "configured_model": model,
                "installed": True,
                "loaded": True,
            }

        def close(self) -> None:
            pass

    monkeypatch.setattr("backend.services.model_manager.VADProvider", FakeVAD)
    monkeypatch.setattr("backend.services.model_manager.STTProvider", FakeSTT)
    monkeypatch.setattr("backend.services.model_manager.TTSProvider", FakeTTS)
    monkeypatch.setattr("backend.services.model_manager.ONNXTTSProvider", FakeTTS)
    monkeypatch.setattr("backend.services.model_manager.LLMProvider", FakeLLM)

    manager = ModelManager(_make_settings())
    try:
        report1 = asyncio.run(manager.warmup_all_async())
        report2 = asyncio.run(manager.warmup_all_async())

        assert counts == {"vad": 1, "stt": 1, "tts": 1, "llm_warm": 1}
        assert report1["overall_status"] == "ready"
        assert report1["cold_init_total_seconds"] is not None
        assert report1["models"]["stt"]["warmed_up"] is True
        assert report1["models"]["tts"]["warmed_up"] is True
        assert report1["models"]["vad"]["warmed_up"] is True
        assert report1["models"]["llm"]["warmed_up"] is True
        assert report2["overall_status"] == "ready"
    finally:
        manager.shutdown()
