"""Centralized thread-safe AI model lifecycle and concurrency manager."""

from __future__ import annotations

import asyncio
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
import logging
import threading
from typing import Any, TypeVar

from fastapi import Request
import httpx
import torch

from backend.core.config import Settings
from engine.llm import LLMProvider
from engine.stt import STTProvider
from engine.tts import TTSProvider

logger = logging.getLogger("voice_ai_platform.model_manager")

T = TypeVar("T")


class ModelInitializationError(RuntimeError):
    """Raised when a local AI provider fails to initialize."""


class ModelUnavailableError(RuntimeError):
    """Raised when a downstream AI service such as Ollama is unavailable."""


class InferenceCapacityError(RuntimeError):
    """Raised when bounded inference concurrency is saturated."""


class InferenceTimeoutError(TimeoutError):
    """Raised when an AI inference request exceeds its configured timeout."""


class ModelManager:
    """Manages lazy/optional preloaded AI providers, locks, and bounded concurrency."""

    def __init__(self, settings: Settings) -> None:
        self._settings = settings

        self._stt: STTProvider | None = None
        self._stt_state: str = "not_loaded"
        self._stt_error: str | None = None
        self._stt_lock = threading.Lock()
        self._stt_infer_lock = threading.Lock()

        self._tts: TTSProvider | None = None
        self._tts_state: str = "not_loaded"
        self._tts_error: str | None = None
        self._tts_lock = threading.Lock()
        self._tts_infer_lock = threading.Lock()

        self._llm: LLMProvider | None = None
        self._llm_lock = threading.Lock()

        max_concurrency = max(1, settings.MAX_CONCURRENT_INFERENCE)
        self._max_concurrency = max_concurrency
        self._inference_semaphore = threading.BoundedSemaphore(max_concurrency)
        self._executor = ThreadPoolExecutor(
            max_workers=max_concurrency + 1,
            thread_name_prefix="voiceai-infer",
        )

    @property
    def settings(self) -> Settings:
        """Return application settings bound to this manager."""
        return self._settings

    @property
    def stt_infer_lock(self) -> threading.Lock:
        """Serialize access to shared Faster Whisper model instance."""
        return self._stt_infer_lock

    @property
    def tts_infer_lock(self) -> threading.Lock:
        """Serialize access to shared Kokoro TTS pipeline instance."""
        return self._tts_infer_lock

    def _configure_torch_threads(self) -> None:
        """Preserve configured PyTorch CPU thread budget."""
        target = max(1, self._settings.PYTORCH_CPU_THREADS)
        if torch.get_num_threads() != target:
            torch.set_num_threads(target)

    def get_stt(self) -> STTProvider:
        """Return the singleton STTProvider, loading lazily in a thread-safe manner."""
        if self._stt is not None and self._stt_state == "ready":
            return self._stt

        with self._stt_lock:
            if self._stt is not None and self._stt_state == "ready":
                return self._stt

            self._stt_state = "loading"
            self._stt_error = None
            try:
                self._configure_torch_threads()
                provider = STTProvider(
                    model_size=self._settings.STT_MODEL,
                    device=self._settings.STT_DEVICE,
                    compute_type=self._settings.STT_COMPUTE_TYPE,
                    cpu_threads=self._settings.STT_CPU_THREADS,
                )
                self._stt = provider
                self._stt_state = "ready"
                logger.info(
                    "STTProvider initialized (model=%s, device=%s, compute=%s)",
                    self._settings.STT_MODEL,
                    self._settings.STT_DEVICE,
                    self._settings.STT_COMPUTE_TYPE,
                )
                return provider
            except Exception as exc:
                self._stt = None
                self._stt_state = "failed"
                self._stt_error = f"Initialization failed ({type(exc).__name__})."
                logger.error("Failed to initialize STTProvider: %s", type(exc).__name__)
                raise ModelInitializationError(
                    "Speech-to-Text model failed to initialize."
                ) from exc

    def get_tts(self) -> TTSProvider:
        """Return the singleton TTSProvider, loading lazily in a thread-safe manner."""
        if self._tts is not None and self._tts_state == "ready":
            return self._tts

        with self._tts_lock:
            if self._tts is not None and self._tts_state == "ready":
                return self._tts

            self._tts_state = "loading"
            self._tts_error = None
            try:
                self._configure_torch_threads()
                provider = TTSProvider(
                    voice=self._settings.TTS_VOICE,
                    device=self._settings.TTS_DEVICE,
                )
                if self._settings.WARMUP_MODELS_ON_LOAD:
                    provider.warmup()
                self._tts = provider
                self._tts_state = "ready"
                logger.info(
                    "TTSProvider initialized (model=%s, device=%s)",
                    self._settings.TTS_MODEL,
                    self._settings.TTS_DEVICE,
                )
                return provider
            except Exception as exc:
                self._tts = None
                self._tts_state = "failed"
                self._tts_error = f"Initialization failed ({type(exc).__name__})."
                logger.error("Failed to initialize TTSProvider: %s", type(exc).__name__)
                raise ModelInitializationError(
                    "Text-to-Speech model failed to initialize."
                ) from exc

    def get_llm(self) -> LLMProvider:
        """Return the shared Ollama LLMProvider client wrapper."""
        if self._llm is not None:
            return self._llm

        with self._llm_lock:
            if self._llm is not None:
                return self._llm

            provider = LLMProvider(
                model=self._settings.LLM_MODEL,
                base_url=self._settings.OLLAMA_URL,
                context_size=self._settings.LLM_CONTEXT_SIZE,
            )
            if self._settings.WARMUP_MODELS_ON_LOAD:
                provider.warmup()
            self._llm = provider
            logger.info(
                "LLMProvider client initialized (model=%s)",
                self._settings.LLM_MODEL,
            )
            return provider

    def try_acquire_inference_slot(self) -> bool:
        """Attempt to acquire a bounded inference slot without blocking the event loop."""
        return self._inference_semaphore.acquire(
            timeout=self._settings.INFERENCE_ACQUIRE_TIMEOUT_SECONDS
        )

    def release_inference_slot(self) -> None:
        """Release a previously acquired inference slot."""
        self._inference_semaphore.release()

    def submit_inference(self, fn: Callable[..., T], *args: Any, **kwargs: Any):
        """Submit work to the bounded executor; caller owns slot acquisition."""
        loop = asyncio.get_running_loop()
        return loop.run_in_executor(self._executor, lambda: fn(*args, **kwargs))

    async def run_with_capacity(
        self,
        fn: Callable[..., T],
        *args: Any,
        timeout: float | None = None,
        **kwargs: Any,
    ) -> T:
        """Execute blocking inference in the thread pool with bounded concurrency.

        Capacity is released in the worker's `finally` block so a request timeout
        does not prematurely free the permit while native inference is still running.
        """
        if not self.try_acquire_inference_slot():
            raise InferenceCapacityError(
                "Inference service is at capacity. Please retry shortly."
            )

        def _guarded_worker() -> T:
            try:
                return fn(*args, **kwargs)
            finally:
                self.release_inference_slot()

        try:
            future = self.submit_inference(_guarded_worker)
        except Exception:
            self.release_inference_slot()
            raise

        if timeout is not None:
            try:
                return await asyncio.wait_for(asyncio.shield(future), timeout=timeout)
            except TimeoutError as exc:
                raise InferenceTimeoutError("Inference request timed out.") from exc

        return await future

    def preload_startup_models(self) -> None:
        """Optionally preload models when PRELOAD_MODELS_ON_STARTUP is enabled."""
        if not self._settings.PRELOAD_MODELS_ON_STARTUP:
            return

        logger.info("PRELOAD_MODELS_ON_STARTUP enabled; initializing local models.")
        self.get_stt()
        self.get_tts()
        self.get_llm()

    def _check_ollama_sync(self) -> dict[str, Any]:
        """Query Ollama /api/tags and /api/ps with a short timeout."""
        llm = self.get_llm()
        try:
            return llm.check_health(
                model=self._settings.LLM_MODEL,
                timeout=self._settings.OLLAMA_HEALTH_TIMEOUT_SECONDS,
            )
        except (httpx.HTTPError, ValueError, RuntimeError):
            return {
                "reachable": False,
                "configured_model": self._settings.LLM_MODEL,
                "installed": False,
                "loaded": False,
            }

    async def get_models_health(self) -> dict[str, Any]:
        """Inspect actual Ollama connectivity and managed STT/TTS states without loading."""
        loop = asyncio.get_running_loop()
        ollama_info = await loop.run_in_executor(self._executor, self._check_ollama_sync)

        if not ollama_info["reachable"]:
            llm_state = "unavailable"
        elif not ollama_info["installed"]:
            llm_state = "unavailable"
        elif ollama_info["loaded"]:
            llm_state = "ready"
        else:
            llm_state = "not_loaded"

        if self._stt_state == "ready" and self._tts_state == "ready" and llm_state == "ready":
            overall_status = "ready"
        elif (
            self._stt_state == "failed"
            or self._tts_state == "failed"
            or llm_state == "unavailable"
        ):
            overall_status = "degraded"
        else:
            overall_status = "not_ready"

        return {
            "overall_status": overall_status,
            "ollama": {
                "reachable": ollama_info["reachable"],
                "configured_model": ollama_info["configured_model"],
                "installed": ollama_info["installed"],
                "loaded": ollama_info["loaded"],
            },
            "models": {
                "llm": {
                    "model_id": self._settings.LLM_MODEL,
                    "provider": "Ollama",
                    "status": llm_state,
                    "installed": ollama_info["installed"],
                    "loaded": ollama_info["loaded"],
                    "error": None if ollama_info["reachable"] else "Ollama service unreachable.",
                },
                "stt": {
                    "model_id": self._settings.STT_MODEL,
                    "provider": "Faster Whisper",
                    "device": self._settings.STT_DEVICE,
                    "status": self._stt_state,
                    "error": self._stt_error,
                },
                "tts": {
                    "model_id": self._settings.TTS_MODEL,
                    "provider": "Kokoro",
                    "device": self._settings.TTS_DEVICE,
                    "status": self._tts_state,
                    "error": self._tts_error,
                },
                "vad": {
                    "model_id": "silero-vad",
                    "provider": "Silero",
                    "device": "cpu",
                    "status": "not_loaded",
                    "error": None,
                },
            },
        }

    def shutdown(self) -> None:
        """Release managed providers, HTTP clients, and executor threads."""
        with self._llm_lock:
            if self._llm is not None:
                try:
                    self._llm.close()
                except Exception:
                    logger.warning("Failed to close LLM HTTP client cleanly.")
                self._llm = None

        with self._stt_lock:
            self._stt = None
            self._stt_state = "not_loaded"
            self._stt_error = None

        with self._tts_lock:
            self._tts = None
            self._tts_state = "not_loaded"
            self._tts_error = None

        self._executor.shutdown(wait=False, cancel_futures=True)
        logger.info("ModelManager resources released.")


def get_model_manager(request: Request) -> ModelManager:
    """FastAPI dependency returning the application-scoped ModelManager."""
    return request.app.state.model_manager
