"""Reusable Kokoro ONNX Text-to-Speech provider compatible with TTSProvider."""

from __future__ import annotations

from pathlib import Path
import re
import threading
import time
from typing import Any

from kokoro_onnx import Kokoro
import numpy as np
import onnxruntime as ort

DEFAULT_ONNX_MODEL_PATH = Path("models/kokoro-onnx/kokoro-v1.0.onnx")
DEFAULT_ONNX_VOICES_PATH = Path("models/kokoro-onnx/voices-v1.0.bin")

_KOKORO_LANG_MAP = {
    "a": "en-us",
    "en": "en-us",
    "en-us": "en-us",
    "b": "en-gb",
    "en-gb": "en-gb",
    "e": "es",
    "es": "es",
    "f": "fr-fr",
    "fr": "fr-fr",
    "i": "it",
    "it": "it",
    "j": "ja",
    "ja": "ja",
    "p": "pt-br",
    "pt": "pt-br",
    "z": "cmn",
    "zh": "cmn",
}

_PROJECT_ROOT = Path(__file__).resolve().parent.parent


def resolve_onnx_asset_path(raw_path: str | Path) -> Path:
    """Resolve an ONNX model or voice asset path without touching temp directories."""
    candidate = Path(raw_path)
    if candidate.is_absolute():
        return candidate
    cwd_candidate = Path.cwd() / candidate
    if cwd_candidate.exists():
        return cwd_candidate
    return _PROJECT_ROOT / candidate


def normalize_kokoro_onnx_lang(language: str | None) -> str:
    """Map Kokoro single-letter or ISO language codes to kokoro-onnx phonemizer tags."""
    if not language or not language.strip():
        return "en-us"
    cleaned = language.strip().lower()
    return _KOKORO_LANG_MAP.get(cleaned, cleaned)


_SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?।])\s+")


def _split_tts_sentences(text: str) -> list[str]:
    """Split multi-sentence text cleanly for low-latency incremental Kokoro ONNX streaming."""
    cleaned = " ".join((text or "").split()).strip()
    if not cleaned:
        return []
    raw_parts = [p.strip() for p in _SENTENCE_SPLIT_RE.split(cleaned) if p.strip()]
    if len(raw_parts) <= 1:
        return [cleaned]
    merged: list[str] = []
    for part in raw_parts:
        if merged and len(merged[-1]) < 12:
            merged[-1] = f"{merged[-1]} {part}"
        else:
            merged.append(part)
    if len(merged) > 1 and len(merged[-1]) < 10:
        tail = merged.pop()
        merged[-1] = f"{merged[-1]} {tail}"
    return merged


class ONNXTTSProvider:
    """Managed Kokoro-82M ONNX Runtime TTS provider preserving TTSProvider's interface."""

    def __init__(
        self,
        voice: str = "af_heart",
        language: str = "a",
        speed: float = 1.0,
        device: str = "cpu",
        execution_provider: str = "CPUExecutionProvider",
        intra_op_threads: int = 8,
        inter_op_threads: int = 1,
        model_path: str | Path = DEFAULT_ONNX_MODEL_PATH,
        voices_path: str | Path = DEFAULT_ONNX_VOICES_PATH,
    ) -> None:
        self.voice = voice
        self.language = normalize_kokoro_onnx_lang(language)
        self.speed = float(speed)
        self.sample_rate = 24000
        self.device = device
        self.runtime = "onnx"
        self.execution_provider = execution_provider
        self.intra_op_threads = max(1, int(intra_op_threads))
        self.inter_op_threads = max(1, int(inter_op_threads))
        self.model_path = resolve_onnx_asset_path(model_path)
        self.voices_path = resolve_onnx_asset_path(voices_path)
        self._infer_lock = threading.Lock()
        self.metrics: dict[str, Any] = {}

        if not self.model_path.is_file() or self.model_path.stat().st_size == 0:
            raise FileNotFoundError(
                f"Kokoro ONNX model weights not found or empty at '{self.model_path}'. "
                "Download kokoro-v1.0.onnx per README instructions or switch TTS_RUNTIME=pytorch."
            )
        if not self.voices_path.is_file() or self.voices_path.stat().st_size == 0:
            raise FileNotFoundError(
                f"Kokoro ONNX voice pack not found or empty at '{self.voices_path}'. "
                "Download voices-v1.0.bin per README instructions or switch TTS_RUNTIME=pytorch."
            )

        available_providers = ort.get_available_providers()
        if execution_provider not in available_providers:
            raise RuntimeError(
                f"ONNX execution provider '{execution_provider}' is unavailable. "
                f"Available providers: {available_providers}."
            )

        session_opts = ort.SessionOptions()
        session_opts.intra_op_num_threads = self.intra_op_threads
        session_opts.inter_op_num_threads = self.inter_op_threads
        session_opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL

        session = ort.InferenceSession(
            str(self.model_path),
            sess_options=session_opts,
            providers=[execution_provider],
        )
        self.kokoro = Kokoro.from_session(session, str(self.voices_path))
        self.available_voices = frozenset(self.kokoro.get_voices())
        if self.voice not in self.available_voices:
            raise ValueError(
                f"Configured default voice '{self.voice}' was not found in '{self.voices_path}'."
            )

    def warmup(self) -> float:
        """Run a short warm-up synthesis so ONNX Runtime arenas and phonemizer are ready."""
        start = time.perf_counter()
        for _chunk, _meta in self.stream_pcm("Hello.", voice=self.voice, speed=self.speed):
            pass
        return time.perf_counter() - start

    def stream_pcm(
        self,
        text: str,
        *,
        voice: str | None = None,
        speed: float | None = None,
    ):
        """Yield 24 kHz float32 PCM chunks and timing metadata without mutating shared state."""
        if not text or not text.strip():
            raise ValueError("Text for speech synthesis must not be empty.")

        target_voice = voice or self.voice
        if target_voice not in self.available_voices:
            raise ValueError(
                f"Unsupported Kokoro ONNX voice '{target_voice}'."
            )

        target_speed = float(self.speed if speed is None else speed)
        if not 0.5 <= target_speed <= 2.0:
            raise ValueError(f"Speed must be between 0.5 and 2.0, got {target_speed}.")

        with self._infer_lock:
            start = time.perf_counter()
            last_chunk_at = start
            first_audio: float | None = None
            chunk_index = 0

            segments = _split_tts_sentences(text)
            for segment_text in segments:
                style, _phonemes, batches = self.kokoro._prepare(
                    segment_text,
                    target_voice,
                    target_speed,
                    self.language,
                    is_phonemes=False,
                    sentence_pause=0.25,
                    clause_pause=0.1,
                )

                for batch_phonemes, pause in batches:
                    audio, _edges = self.kokoro._create_batch(
                        batch_phonemes,
                        style,
                        target_speed,
                        trim=True,
                        pause=pause,
                    )
                    chunk = np.asarray(audio, dtype=np.float32).flatten()
                    if chunk.size == 0:
                        continue

                    now = time.perf_counter()
                    if first_audio is None:
                        first_audio = now - start

                    chunk_proc = now - last_chunk_at
                    last_chunk_at = now
                    chunk_dur = float(chunk.size) / float(self.sample_rate)

                    yield chunk, {
                        "chunk_index": chunk_index,
                        "first_audio_latency_seconds": round(first_audio, 4),
                        "processing_time_seconds": round(chunk_proc, 4),
                        "audio_duration_seconds": round(chunk_dur, 4),
                        "sample_rate": self.sample_rate,
                    }
                    chunk_index += 1

        if chunk_index == 0:
            raise RuntimeError("Kokoro ONNX pipeline produced no audio chunks.")

    def synthesize_pcm(
        self,
        text: str,
        *,
        voice: str | None = None,
        speed: float | None = None,
    ) -> tuple[np.ndarray, dict[str, Any]]:
        """Synthesize complete 24 kHz float32 PCM waveform and stage metrics."""
        start = time.perf_counter()
        first_audio: float | None = None
        chunks: list[np.ndarray] = []
        total_samples = 0

        for chunk, chunk_metrics in self.stream_pcm(text, voice=voice, speed=speed):
            if first_audio is None:
                first_audio = chunk_metrics["first_audio_latency_seconds"]
            total_samples += len(chunk)
            chunks.append(chunk)

        full_audio = np.concatenate(chunks)
        total_time = time.perf_counter() - start
        audio_duration = float(total_samples) / float(self.sample_rate)

        metrics = {
            "first_audio_latency_seconds": round(
                first_audio if first_audio is not None else total_time,
                4,
            ),
            "processing_time_seconds": round(total_time, 4),
            "audio_duration_seconds": round(audio_duration, 4),
            "sample_rate": self.sample_rate,
            "rtf": round(total_time / audio_duration, 4) if audio_duration > 0 else None,
        }
        return full_audio, metrics

    def stream(self, text: str):
        """Legacy streaming generator yielding raw float32 PCM chunks and populating `metrics`."""
        self.metrics = {}
        if not text or not text.strip():
            return
        start = time.perf_counter()
        first_audio: float | None = None
        total_samples = 0
        for chunk, meta in self.stream_pcm(text):
            if first_audio is None:
                first_audio = meta["first_audio_latency_seconds"]
            total_samples += len(chunk)
            yield chunk
        total_time = time.perf_counter() - start
        duration = total_samples / self.sample_rate
        self.metrics = {
            "first_audio_latency": first_audio,
            "total_latency": total_time,
            "audio_duration": duration,
            "rtf": total_time / duration if duration > 0 else None,
        }

    def generate(self, text: str) -> np.ndarray | None:
        """Legacy blocking synthesis helper."""
        chunks = list(self.stream(text))
        if not chunks:
            return None
        return np.concatenate(chunks)
