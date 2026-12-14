"""Centralized thread-safe AI model lifecycle and concurrency manager."""

from __future__ import annotations

import asyncio
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
import logging
import os
import threading
import time
from typing import Any, TypeVar

from fastapi import Request
import httpx
import torch

from backend.core.config import Settings
from backend.core.profiles import SUPPORTED_TTS_RUNTIMES
from engine.embeddings import EmbeddingProvider
from engine.llm import LLMProvider
from engine.stt import STTProvider
from engine.tts import TTSProvider
from engine.tts_onnx import ONNXTTSProvider
from engine.vad import VADProvider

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
        self._stt_model_id: str | None = None
        self._stt_state: str = "not_loaded"
        self._stt_error: str | None = None
        self._stt_load_seconds: float | None = None
        self._stt_warmup_seconds: float | None = None
        self._stt_warmed: bool = False
        self._stt_lock = threading.Lock()
        self._stt_infer_lock = threading.Lock()

        self._tts: TTSProvider | ONNXTTSProvider | None = None
        self._tts_runtime: str | None = None
        self._tts_state: str = "not_loaded"
        self._tts_error: str | None = None
        self._tts_load_seconds: float | None = None
        self._tts_warmup_seconds: float | None = None
        self._tts_warmed: bool = False
        self._tts_lock = threading.Lock()
        self._tts_infer_lock = threading.Lock()

        self._llm: LLMProvider | None = None
        self._llm_warmup_seconds: float | None = None
        self._llm_warmed: bool = False
        self._llm_lock = threading.Lock()

        self._vad: VADProvider | None = None
        self._vad_state: str = "not_loaded"
        self._vad_error: str | None = None
        self._vad_load_seconds: float | None = None
        self._vad_warmup_seconds: float | None = None
        self._vad_warmed: bool = False
        self._vad_lock = threading.Lock()

        self._embedding: EmbeddingProvider | None = None
        self._embedding_lock = threading.Lock()

        max_concurrency = max(1, settings.MAX_CONCURRENT_INFERENCE)
        self._max_concurrency = max_concurrency
        self._inference_semaphore = threading.BoundedSemaphore(max_concurrency)
        self._in_flight_lock = threading.Lock()
        self._in_flight_count = 0
        self._executor = ThreadPoolExecutor(
            max_workers=max_concurrency + 1,
            thread_name_prefix="voiceai-infer",
        )

    @property
    def in_flight_inference_count(self) -> int:
        """Return number of inference tasks currently holding a capacity slot."""
        with self._in_flight_lock:
            return self._in_flight_count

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
        """Preserve configured PyTorch CPU intra/inter-op threads and passive OpenMP waiting."""
        target = max(1, self._settings.PYTORCH_CPU_THREADS)
        interop_target = max(1, getattr(self._settings, "PYTORCH_INTEROP_THREADS", 1))
        os.environ.setdefault("OMP_WAIT_POLICY", "PASSIVE")
        os.environ.setdefault("KMP_BLOCKTIME", "0")
        os.environ.setdefault("OMP_NUM_THREADS", str(target))
        os.environ.setdefault("MKL_NUM_THREADS", str(target))
        if torch.get_num_threads() != target:
            torch.set_num_threads(target)
        if torch.get_num_interop_threads() != interop_target:
            try:
                torch.set_num_interop_threads(interop_target)
            except RuntimeError:
                pass

    def get_stt(self, model_size: str | None = None) -> STTProvider:
        """Return bounded single-slot STTProvider, switching lazily only if model_size differs."""
        target_model = (model_size or self._settings.STT_MODEL).strip()
        if (
            self._stt is not None
            and self._stt_state == "ready"
            and (self._stt_model_id is None or self._stt_model_id == target_model)
        ):
            return self._stt

        with self._stt_lock:
            if (
                self._stt is not None
                and self._stt_state == "ready"
                and (self._stt_model_id is None or self._stt_model_id == target_model)
            ):
                return self._stt

            # Keep at most one Whisper instance in memory to avoid unbounded caches.
            with self._stt_infer_lock:
                self._stt = None
                self._stt_warmed = False
                self._stt_warmup_seconds = None
                self._stt_state = "loading"
                self._stt_error = None
                try:
                    self._configure_torch_threads()
                    target_beam = (
                        3
                        if target_model == "small" and target_model != self._settings.STT_MODEL
                        else self._settings.STT_BEAM_SIZE
                    )
                    t0 = time.perf_counter()
                    try:
                        provider = STTProvider(
                            model_size=target_model,
                            device=self._settings.STT_DEVICE,
                            compute_type=self._settings.STT_COMPUTE_TYPE,
                            cpu_threads=self._settings.STT_CPU_THREADS,
                            beam_size=target_beam,
                            num_workers=self._settings.STT_NUM_WORKERS,
                        )
                    except TypeError:
                        # Compatibility fallback for simplified test doubles overriding STTProvider.
                        provider = STTProvider(
                            model_size=target_model,
                            device=self._settings.STT_DEVICE,
                            compute_type=self._settings.STT_COMPUTE_TYPE,
                            cpu_threads=self._settings.STT_CPU_THREADS,
                            beam_size=target_beam,
                        )
                    self._stt_load_seconds = round(time.perf_counter() - t0, 4)
                    if self._settings.WARMUP_MODELS_ON_LOAD and hasattr(provider, "warmup"):
                        t_w = time.perf_counter()
                        provider.warmup()
                        self._stt_warmup_seconds = round(time.perf_counter() - t_w, 4)
                        self._stt_warmed = True
                    self._stt = provider
                    self._stt_model_id = target_model
                    self._stt_state = "ready"
                    logger.info(
                        "STTProvider initialized (model=%s, device=%s, compute=%s, threads=%d, workers=%d, load=%.3fs)",
                        target_model,
                        getattr(provider, "device", self._settings.STT_DEVICE),
                        getattr(provider, "compute_type", self._settings.STT_COMPUTE_TYPE),
                        self._settings.STT_CPU_THREADS,
                        self._settings.STT_NUM_WORKERS,
                        self._stt_load_seconds,
                    )
                    return provider
                except Exception as exc:
                    self._stt = None
                    self._stt_model_id = None
                    self._stt_state = "failed"
                    self._stt_error = f"Initialization failed ({type(exc).__name__})."
                    logger.error("Failed to initialize STTProvider (%s): %s", target_model, type(exc).__name__)
                    raise ModelInitializationError(
                        "Speech-to-Text model failed to initialize."
                    ) from exc

    def get_tts(self, runtime: str | None = None) -> TTSProvider | ONNXTTSProvider:
        """Return bounded single-slot Kokoro TTS provider (ONNX default or PyTorch fallback)."""
        target_runtime = (runtime or self._settings.TTS_RUNTIME).strip().lower()
        if target_runtime not in SUPPORTED_TTS_RUNTIMES:
            raise ModelInitializationError(
                f"Unsupported TTS runtime '{target_runtime}'. Expected 'onnx' or 'pytorch'."
            )

        if (
            self._tts is not None
            and self._tts_state == "ready"
            and (self._tts_runtime is None or self._tts_runtime == target_runtime)
        ):
            return self._tts

        with self._tts_lock:
            if (
                self._tts is not None
                and self._tts_state == "ready"
                and (self._tts_runtime is None or self._tts_runtime == target_runtime)
            ):
                return self._tts

            # Release previous TTS runtime before loading alternative to avoid simultaneous RAM footprint.
            with self._tts_infer_lock:
                self._tts = None
                self._tts_warmed = False
                self._tts_warmup_seconds = None
                self._tts_state = "loading"
                self._tts_error = None
                try:
                    self._configure_torch_threads()
                    t0 = time.perf_counter()
                    if target_runtime == "onnx":
                        provider = ONNXTTSProvider(
                            voice=self._settings.TTS_VOICE,
                            device=self._settings.TTS_DEVICE,
                            execution_provider=self._settings.TTS_ONNX_PROVIDER,
                            intra_op_threads=self._settings.TTS_ONNX_INTRA_OP_THREADS,
                            inter_op_threads=self._settings.TTS_ONNX_INTER_OP_THREADS,
                            model_path=self._settings.TTS_ONNX_MODEL_PATH,
                            voices_path=self._settings.TTS_ONNX_VOICES_PATH,
                        )
                    else:
                        provider = TTSProvider(
                            voice=self._settings.TTS_VOICE,
                            device=self._settings.TTS_DEVICE,
                        )
                    self._tts_load_seconds = round(time.perf_counter() - t0, 4)
                    if self._settings.WARMUP_MODELS_ON_LOAD and hasattr(provider, "warmup"):
                        t_w = time.perf_counter()
                        provider.warmup()
                        self._tts_warmup_seconds = round(time.perf_counter() - t_w, 4)
                        self._tts_warmed = True
                    self._tts = provider
                    self._tts_runtime = target_runtime
                    self._tts_state = "ready"
                    logger.info(
                        "TTSProvider initialized (model=%s, runtime=%s, device=%s, load=%.3fs)",
                        self._settings.TTS_MODEL,
                        target_runtime,
                        self._settings.TTS_DEVICE,
                        self._tts_load_seconds,
                    )
                    return provider
                except Exception as exc:
                    self._tts = None
                    self._tts_runtime = None
                    self._tts_state = "failed"
                    self._tts_error = f"Initialization failed ({type(exc).__name__})."
                    logger.error(
                        "Failed to initialize TTSProvider (runtime=%s): %s",
                        target_runtime,
                        type(exc).__name__,
                    )
                    raise ModelInitializationError(
                        f"Text-to-Speech runtime '{target_runtime}' failed to initialize ({type(exc).__name__})."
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
            if self._settings.WARMUP_MODELS_ON_LOAD and hasattr(provider, "warmup"):
                t_w = time.perf_counter()
                provider.warmup()
                self._llm_warmup_seconds = round(time.perf_counter() - t_w, 4)
                self._llm_warmed = True
            self._llm = provider
            logger.info(
                "LLMProvider client initialized (model=%s)",
                self._settings.LLM_MODEL,
            )
            return provider

    def get_vad(self) -> VADProvider:
        """Return the singleton Silero VADProvider, loading lazily in a thread-safe manner."""
        if self._vad is not None and self._vad_state == "ready":
            return self._vad

        with self._vad_lock:
            if self._vad is not None and self._vad_state == "ready":
                return self._vad

            self._vad_state = "loading"
            self._vad_error = None
            try:
                self._configure_torch_threads()
                t0 = time.perf_counter()
                provider = VADProvider(
                    cpu_threads=self._settings.PYTORCH_CPU_THREADS,
                )
                self._configure_torch_threads()
                self._vad_load_seconds = round(time.perf_counter() - t0, 4)
                if self._settings.WARMUP_MODELS_ON_LOAD and hasattr(provider, "warmup"):
                    t_w = time.perf_counter()
                    provider.warmup()
                    self._vad_warmup_seconds = round(time.perf_counter() - t_w, 4)
                    self._vad_warmed = True
                self._vad = provider
                self._vad_state = "ready"
                logger.info("VADProvider initialized (silero-vad, load=%.3fs)", self._vad_load_seconds)
                return provider
            except Exception as exc:
                self._vad = None
                self._vad_state = "failed"
                self._vad_error = f"Initialization failed ({type(exc).__name__})."
                logger.error("Failed to initialize VADProvider: %s", type(exc).__name__)
                raise ModelInitializationError(
                    "Silero VAD model failed to initialize."
                ) from exc

    def try_acquire_inference_slot(self) -> bool:
        """Attempt to acquire a bounded inference slot without blocking the event loop."""
        acquired = self._inference_semaphore.acquire(
            timeout=self._settings.INFERENCE_ACQUIRE_TIMEOUT_SECONDS
        )
        if acquired:
            with self._in_flight_lock:
                self._in_flight_count += 1
        return acquired

    def release_inference_slot(self) -> None:
        """Release a previously acquired inference slot."""
        with self._in_flight_lock:
            if self._in_flight_count > 0:
                self._in_flight_count -= 1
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

    def get_embedding(self) -> EmbeddingProvider:
        """Return the singleton lazy-loading CPU EmbeddingProvider instance."""
        if self._embedding is not None:
            return self._embedding

        with self._embedding_lock:
            if self._embedding is not None:
                return self._embedding

            provider = EmbeddingProvider(
                model_id=self._settings.EMBEDDING_MODEL,
                revision=self._settings.EMBEDDING_MODEL_REVISION,
                device=self._settings.EMBEDDING_DEVICE,
                batch_size=self._settings.EMBEDDING_BATCH_SIZE,
                max_seq_length=self._settings.EMBEDDING_MAX_SEQ_LENGTH,
                normalize=self._settings.EMBEDDING_NORMALIZE,
                query_instruction=self._settings.EMBEDDING_QUERY_INSTRUCTION,
                local_files_only=self._settings.EMBEDDING_LOCAL_FILES_ONLY,
            )
            self._embedding = provider
            return provider

    def warmup_embedding(self) -> float:
        """Explicitly initialize and warm up the local embedding engine."""
        provider = self.get_embedding()
        try:
            return provider.warmup()
        except Exception as exc:
            raise ModelInitializationError(
                f"Embedding model failed to initialize ({type(exc).__name__})."
            ) from exc

    def warmup_all(self, *, include_embeddings: bool = False) -> None:
        """Load and warm up Silero VAD, Whisper STT, Kokoro TTS, and Ollama LLM once."""
        self._configure_torch_threads()
        vad = self.get_vad()
        if not self._vad_warmed and hasattr(vad, "warmup"):
            t_w = time.perf_counter()
            vad.warmup()
            self._vad_warmup_seconds = round(time.perf_counter() - t_w, 4)
            self._vad_warmed = True

        stt = self.get_stt()
        if not self._stt_warmed and hasattr(stt, "warmup"):
            with self._stt_infer_lock:
                t_w = time.perf_counter()
                stt.warmup()
                self._stt_warmup_seconds = round(time.perf_counter() - t_w, 4)
                self._stt_warmed = True

        tts = self.get_tts()
        if not self._tts_warmed and hasattr(tts, "warmup"):
            with self._tts_infer_lock:
                self._configure_torch_threads()
                t_w = time.perf_counter()
                tts.warmup()
                self._tts_warmup_seconds = round(time.perf_counter() - t_w, 4)
                self._tts_warmed = True

        llm = self.get_llm()
        if not self._llm_warmed and hasattr(llm, "warmup"):
            try:
                t_w = time.perf_counter()
                llm.warmup()
                self._llm_warmup_seconds = round(time.perf_counter() - t_w, 4)
                self._llm_warmed = True
            except (httpx.HTTPError, RuntimeError, ValueError) as exc:
                logger.warning("LLM warmup skipped/unavailable: %s", type(exc).__name__)

        if include_embeddings:
            self.warmup_embedding()

        logger.info(
            "Model warmup complete (torch_threads=%d, torch_interop=%d, stt_threads=%d)",
            torch.get_num_threads(),
            torch.get_num_interop_threads(),
            self._settings.STT_CPU_THREADS,
        )

    async def warmup_all_async(
        self,
        *,
        include_embeddings: bool = False,
        ingestion_manager: Any | None = None,
    ) -> dict[str, Any]:
        """Run warmup_all off the event loop and return updated model health."""
        loop = asyncio.get_running_loop()
        await loop.run_in_executor(
            self._executor,
            lambda: self.warmup_all(include_embeddings=include_embeddings),
        )
        return await self.get_models_health(ingestion_manager=ingestion_manager)

    def preload_startup_models(self) -> None:
        """Optionally preload and warm up models when PRELOAD_MODELS_ON_STARTUP is enabled."""
        if not self._settings.PRELOAD_MODELS_ON_STARTUP:
            return

        logger.info("PRELOAD_MODELS_ON_STARTUP enabled; initializing local models.")
        self.warmup_all()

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

    async def get_models_health(
        self,
        *,
        ingestion_manager: Any | None = None,
    ) -> dict[str, Any]:
        """Inspect actual Ollama connectivity and managed STT/TTS/Embedding states without loading."""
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

        if self._embedding is not None:
            emb_health = self._embedding.health()
        else:
            emb_health = {
                "model_id": self._settings.EMBEDDING_MODEL,
                "revision": self._settings.EMBEDDING_MODEL_REVISION or "main",
                "device": self._settings.EMBEDDING_DEVICE,
                "dimension": 384 if self._settings.EMBEDDING_MODEL == "BAAI/bge-small-en-v1.5" else None,
                "multilingual": False,
                "status": "not_loaded",
                "warmed_up": False,
                "load_time_seconds": None,
                "warmup_time_seconds": None,
                "error": None,
            }

        if self._stt_state == "ready" and self._tts_state == "ready" and llm_state == "ready":
            overall_status = "ready"
        elif (
            self._stt_state == "failed"
            or self._tts_state == "failed"
            or emb_health["status"] == "failed"
            or llm_state == "unavailable"
        ):
            overall_status = "degraded"
        else:
            overall_status = "not_ready"

        cold_parts = [
            t
            for t in (
                self._vad_load_seconds,
                self._vad_warmup_seconds,
                self._stt_load_seconds,
                self._stt_warmup_seconds,
                self._tts_load_seconds,
                self._tts_warmup_seconds,
                self._llm_warmup_seconds,
                emb_health.get("load_time_seconds"),
                emb_health.get("warmup_time_seconds"),
            )
            if t is not None
        ]
        cold_init_total = round(sum(cold_parts), 4) if cold_parts else None

        queue_status = (
            ingestion_manager.status_summary()
            if ingestion_manager is not None and hasattr(ingestion_manager, "status_summary")
            else None
        )

        return {
            "overall_status": overall_status,
            "cold_init_total_seconds": cold_init_total,
            "ingestion_queue": queue_status,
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
                    "warmed_up": self._llm_warmed or ollama_info["loaded"],
                    "load_time_seconds": None,
                    "warmup_time_seconds": self._llm_warmup_seconds,
                    "error": None if ollama_info["reachable"] else "Ollama service unreachable.",
                },
                "stt": {
                    "model_id": self._stt_model_id or self._settings.STT_MODEL,
                    "provider": "Faster Whisper",
                    "device": getattr(self._stt, "device", self._settings.STT_DEVICE),
                    "status": self._stt_state,
                    "warmed_up": self._stt_warmed,
                    "load_time_seconds": self._stt_load_seconds,
                    "warmup_time_seconds": self._stt_warmup_seconds,
                    "error": self._stt_error,
                },
                "tts": {
                    "model_id": self._settings.TTS_MODEL,
                    "provider": (
                        "Kokoro ONNX"
                        if (self._tts_runtime or self._settings.TTS_RUNTIME) == "onnx"
                        else "Kokoro PyTorch"
                    ),
                    "device": self._settings.TTS_DEVICE,
                    "status": self._tts_state,
                    "warmed_up": self._tts_warmed,
                    "load_time_seconds": self._tts_load_seconds,
                    "warmup_time_seconds": self._tts_warmup_seconds,
                    "error": self._tts_error,
                },
                "vad": {
                    "model_id": "silero-vad",
                    "provider": "Silero",
                    "device": "cpu",
                    "status": self._vad_state,
                    "warmed_up": self._vad_warmed,
                    "load_time_seconds": self._vad_load_seconds,
                    "warmup_time_seconds": self._vad_warmup_seconds,
                    "error": self._vad_error,
                },
                "embedding": {
                    "model_id": emb_health["model_id"],
                    "provider": "SentenceTransformers",
                    "device": emb_health["device"],
                    "status": emb_health["status"],
                    "warmed_up": emb_health["warmed_up"],
                    "dimension": emb_health["dimension"],
                    "revision": emb_health["revision"],
                    "multilingual": emb_health["multilingual"],
                    "load_time_seconds": emb_health["load_time_seconds"],
                    "warmup_time_seconds": emb_health["warmup_time_seconds"],
                    "error": emb_health["error"],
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
                self._llm_warmup_seconds = None
                self._llm_warmed = False

        with self._stt_lock:
            self._stt = None
            self._stt_model_id = None
            self._stt_state = "not_loaded"
            self._stt_error = None
            self._stt_load_seconds = None
            self._stt_warmup_seconds = None
            self._stt_warmed = False

        with self._tts_lock:
            self._tts = None
            self._tts_runtime = None
            self._tts_state = "not_loaded"
            self._tts_error = None
            self._tts_load_seconds = None
            self._tts_warmup_seconds = None
            self._tts_warmed = False

        with self._vad_lock:
            self._vad = None
            self._vad_state = "not_loaded"
            self._vad_error = None
            self._vad_load_seconds = None
            self._vad_warmup_seconds = None
            self._vad_warmed = False

        with self._embedding_lock:
            if self._embedding is not None:
                self._embedding.shutdown()
                self._embedding = None

        self._executor.shutdown(wait=False, cancel_futures=True)
        logger.info("ModelManager resources released.")


def get_model_manager(request: Request) -> ModelManager:
    """FastAPI dependency returning the application-scoped ModelManager."""
    return request.app.state.model_manager
