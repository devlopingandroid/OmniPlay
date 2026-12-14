"""Local CPU embedding provider backed by Sentence Transformers."""

from __future__ import annotations

from collections.abc import Sequence
import json
import os
import threading
import time
from typing import Any

import numpy as np
import torch

SUPPORTED_EMBEDDING_MODELS = frozenset({
    "BAAI/bge-small-en-v1.5",
})

EMBEDDING_MODEL_SPECS: dict[str, dict[str, Any]] = {
    "BAAI/bge-small-en-v1.5": {
        "dimension": 384,
        "max_seq_length": 512,
        "license": "MIT",
        "language": "en",
        "multilingual": False,
        "query_instruction": "Represent this sentence for searching relevant passages: ",
    },
}


class EmbeddingProviderError(RuntimeError):
    """Raised when local embedding initialization or inference fails."""


class EmbeddingProvider:
    """Thread-safe reusable local CPU text embedding provider."""

    def __init__(
        self,
        model_id: str = "BAAI/bge-small-en-v1.5",
        *,
        revision: str | None = None,
        device: str = "cpu",
        batch_size: int = 16,
        max_seq_length: int = 512,
        normalize: bool = True,
        query_instruction: str = "Represent this sentence for searching relevant passages: ",
        local_files_only: bool = False,
        allow_unlisted_model: bool = False,
    ) -> None:
        cleaned_id = (model_id or "").strip()
        if not allow_unlisted_model and cleaned_id not in SUPPORTED_EMBEDDING_MODELS:
            supported = ", ".join(sorted(SUPPORTED_EMBEDDING_MODELS))
            raise ValueError(
                f"Unsupported embedding model '{cleaned_id}'. Supported: {supported}."
            )

        self.model_id = cleaned_id
        self.configured_revision = revision.strip() if isinstance(revision, str) and revision.strip() else None
        self.resolved_revision: str = self.configured_revision or "main"
        self.device = (device or "cpu").strip()
        self.batch_size = max(1, min(64, int(batch_size)))
        self.max_seq_length = max(32, min(512, int(max_seq_length)))
        self.normalize = bool(normalize)
        self.query_instruction = query_instruction or ""
        self.local_files_only = bool(local_files_only)

        spec = EMBEDDING_MODEL_SPECS.get(cleaned_id, {})
        self.expected_dimension: int | None = spec.get("dimension")
        self.dimension: int = int(spec.get("dimension") or 384)
        self.multilingual: bool = bool(spec.get("multilingual", False))
        self.license: str = str(spec.get("license", "unknown"))

        self._lock = threading.Lock()
        self._infer_lock = threading.Lock()
        self._model: Any = None
        self._state: str = "not_loaded"
        self._error: str | None = None
        self._load_seconds: float | None = None
        self._warmup_seconds: float | None = None
        self._warmed_up: bool = False

    @property
    def is_initialized(self) -> bool:
        """Return True once the underlying SentenceTransformer model is loaded."""
        return self._model is not None and self._state == "ready"

    def initialize(self) -> None:
        """Lazy-load the SentenceTransformer model on CPU once without trusting remote code."""
        if self._model is not None and self._state == "ready":
            return

        with self._lock:
            if self._model is not None and self._state == "ready":
                return

            self._state = "loading"
            self._error = None
            os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
            try:
                from sentence_transformers import SentenceTransformer

                t0 = time.perf_counter()
                model_kwargs = {"trust_remote_code": False}
                load_kwargs: dict[str, Any] = {
                    "device": self.device,
                    "trust_remote_code": False,
                    "local_files_only": self.local_files_only,
                    "model_kwargs": model_kwargs,
                }
                if self.configured_revision is not None:
                    load_kwargs["revision"] = self.configured_revision

                model = SentenceTransformer(self.model_id, **load_kwargs)
                model.max_seq_length = self.max_seq_length
                if callable(getattr(type(model), "get_embedding_dimension", None)):
                    dim = int(model.get_embedding_dimension())
                else:
                    dim = int(model.get_sentence_embedding_dimension())
                if dim <= 0:
                    raise EmbeddingProviderError(f"Invalid embedding dimension {dim}.")
                if self.expected_dimension is not None and dim != self.expected_dimension:
                    raise EmbeddingProviderError(
                        f"Expected embedding dimension {self.expected_dimension} for {self.model_id}, got {dim}."
                    )

                # Inspect resolved commit hash / revision cleanly when available.
                try:
                    auto_model = model._first_module().auto_model
                    commit_hash = getattr(auto_model.config, "_commit_hash", None)
                    if isinstance(commit_hash, str) and commit_hash.strip():
                        self.resolved_revision = commit_hash.strip()
                except Exception:
                    pass

                self.dimension = dim
                self._model = model
                self._load_seconds = round(time.perf_counter() - t0, 4)
                self._state = "ready"
            except Exception as exc:
                self._model = None
                self._state = "failed"
                self._error = f"Embedding initialization failed ({type(exc).__name__})."
                raise EmbeddingProviderError(self._error) from exc

    def warmup(self) -> float:
        """Initialize and execute a single warm-up inference on CPU."""
        self.initialize()
        t0 = time.perf_counter()
        self.embed_text("OmniPlay embedding engine warm-up sentence.")
        self.embed_query("OmniPlay warm-up query")
        elapsed = time.perf_counter() - t0
        self._warmup_seconds = round(elapsed, 4)
        self._warmed_up = True
        return elapsed

    def get_tokenizer(self) -> Any | None:
        """Return the underlying HuggingFace tokenizer once initialized."""
        if not self.is_initialized:
            return None
        return getattr(self._model, "tokenizer", None)

    def get_preprocessing_config(self) -> dict[str, Any]:
        """Return serialized normalization and tokenization parameters stored alongside vectors."""
        tokenizer = self.get_tokenizer()
        return {
            "model_id": self.model_id,
            "revision": self.resolved_revision,
            "dimension": self.dimension,
            "max_seq_length": self.max_seq_length,
            "normalize_l2": self.normalize,
            "query_instruction": self.query_instruction,
            "tokenizer_class": type(tokenizer).__name__ if tokenizer is not None else "unknown",
        }

    def get_preprocessing_config_json(self) -> str:
        """Return canonical JSON representation of preprocessing config."""
        return json.dumps(self.get_preprocessing_config(), sort_keys=True)

    @torch.inference_mode()
    def embed_batch(
        self,
        texts: Sequence[str],
        *,
        batch_size: int | None = None,
    ) -> tuple[np.ndarray, dict[str, Any]]:
        """Encode a bounded batch of passage strings into validated Float32 vectors."""
        if not texts:
            raise ValueError("texts batch must not be empty.")
        if len(texts) > 256:
            raise ValueError("Batch size request exceeds bounded maximum of 256 passages per call.")

        cleaned = [t.strip() for t in texts]
        if any(not t for t in cleaned):
            raise ValueError("Empty text items are not permitted inside embedding batches.")

        self.initialize()
        eff_batch = self.batch_size if batch_size is None else max(1, min(64, int(batch_size)))

        t0 = time.perf_counter()
        with self._infer_lock:
            raw = self._model.encode(
                cleaned,
                batch_size=eff_batch,
                normalize_embeddings=self.normalize,
                convert_to_numpy=True,
                show_progress_bar=False,
            )
        elapsed = time.perf_counter() - t0

        arr = np.asarray(raw, dtype=np.float32)
        if arr.ndim == 1 and len(cleaned) == 1:
            arr = arr.reshape(1, -1)
        if arr.shape != (len(cleaned), self.dimension):
            raise EmbeddingProviderError(
                f"Embedding output shape mismatch: expected {(len(cleaned), self.dimension)}, got {arr.shape}."
            )
        if not np.all(np.isfinite(arr)):
            raise EmbeddingProviderError("Embedding output contained NaN or infinite values.")

        return arr, {
            "count": len(cleaned),
            "dimension": self.dimension,
            "batch_size": eff_batch,
            "elapsed_seconds": round(elapsed, 4),
            "chunks_per_second": round(len(cleaned) / elapsed, 2) if elapsed > 0 else None,
        }

    def embed_text(self, text: str) -> tuple[np.ndarray, float]:
        """Encode a single passage string into a normalized 1D Float32 vector."""
        if not text or not text.strip():
            raise ValueError("Text for embedding must not be empty.")
        arr, metrics = self.embed_batch([text], batch_size=1)
        return arr[0], float(metrics["elapsed_seconds"])

    def embed_query(self, query: str) -> tuple[np.ndarray, float]:
        """Encode a future search query using the model's documented query instruction."""
        if not query or not query.strip():
            raise ValueError("Query text for embedding must not be empty.")
        formatted = f"{self.query_instruction}{query.strip()}" if self.query_instruction else query.strip()
        arr, metrics = self.embed_batch([formatted], batch_size=1)
        return arr[0], float(metrics["elapsed_seconds"])

    def health(self) -> dict[str, Any]:
        """Return initialization and configuration status without triggering model downloads."""
        return {
            "model_id": self.model_id,
            "revision": self.resolved_revision,
            "device": self.device,
            "dimension": self.dimension,
            "max_seq_length": self.max_seq_length,
            "normalize": self.normalize,
            "multilingual": self.multilingual,
            "status": self._state,
            "warmed_up": self._warmed_up,
            "load_time_seconds": self._load_seconds,
            "warmup_time_seconds": self._warmup_seconds,
            "error": self._error,
        }

    def shutdown(self) -> None:
        """Release the underlying model cleanly under lock."""
        with self._lock:
            self._model = None
            self._state = "not_loaded"
            self._warmed_up = False
            self._load_seconds = None
            self._warmup_seconds = None
            self._error = None
