"""Audio-device-independent Silero VAD provider with per-connection state isolation."""

from __future__ import annotations

import threading
import time
from typing import Any

import numpy as np
import torch


class VADSession:
    """Isolated per-connection Silero VAD state machine without microphone I/O."""

    def __init__(
        self,
        provider: VADProvider,
        *,
        sample_rate: int = 16000,
        chunk_size: int = 512,
        threshold: float = 0.5,
        silence_ms: int = 500,
        speech_pad_ms: int = 30,
        min_speech_ms: int = 128,
    ) -> None:
        if sample_rate not in (8000, 16000):
            raise ValueError("Silero VAD only supports 8000 or 16000 Hz sample rates.")
        if chunk_size != 512 and sample_rate == 16000:
            raise ValueError("Silero VAD at 16000 Hz requires 512-sample frames.")

        self._provider = provider
        self.sample_rate = sample_rate
        self.chunk_size = chunk_size
        self.threshold = threshold
        self.neg_threshold = max(threshold - 0.15, 0.01)
        self.min_silence_samples = sample_rate * silence_ms / 1000.0
        self.speech_pad_samples = sample_rate * speech_pad_ms / 1000.0
        self.min_speech_ms = max(0, int(min_speech_ms))

        self.triggered = False
        self.temp_end = 0
        self.current_sample = 0
        self.last_speech_end = 0
        self.speech_started_at: float | None = None
        self.speech_frame_count = 0
        self.strong_speech_frames = 0
        self.max_speech_prob = 0.0
        self.speech_prob_sum = 0.0

        self._model_state: torch.Tensor | None = None
        self._model_context: torch.Tensor | None = None

    def reset(self) -> None:
        """Reset recurrent VAD tensors and endpoint detection counters."""
        self.triggered = False
        self.temp_end = 0
        self.current_sample = 0
        self.last_speech_end = 0
        self.speech_started_at = None
        self.speech_frame_count = 0
        self.strong_speech_frames = 0
        self.max_speech_prob = 0.0
        self.speech_prob_sum = 0.0
        self._model_state = None
        self._model_context = None

    def process_frame(self, frame: np.ndarray) -> dict[str, Any] | None:
        """Evaluate one 512-sample float32 frame and return start/end/cancel events."""
        if frame.ndim != 1 or frame.shape[0] != self.chunk_size:
            raise ValueError(
                f"Expected 1D frame of {self.chunk_size} samples, got {frame.shape}."
            )

        tensor = torch.from_numpy(np.ascontiguousarray(frame, dtype=np.float32))
        speech_prob, self._model_state, self._model_context = self._provider.infer(
            tensor,
            sample_rate=self.sample_rate,
            model_state=self._model_state,
            model_context=self._model_context,
        )

        self.current_sample += self.chunk_size

        if speech_prob >= self.threshold and self.temp_end:
            self.temp_end = 0

        if speech_prob >= self.threshold and not self.triggered:
            self.triggered = True
            self.speech_started_at = time.perf_counter()
            self.speech_frame_count = 1
            self.strong_speech_frames = 1
            self.max_speech_prob = speech_prob
            self.speech_prob_sum = speech_prob
            speech_start = max(
                self.last_speech_end,
                self.current_sample - self.speech_pad_samples - self.chunk_size,
            )
            return {"start": int(speech_start), "prob": speech_prob}

        if self.triggered:
            if speech_prob >= self.neg_threshold:
                self.speech_frame_count += 1
                self.speech_prob_sum += speech_prob
            if speech_prob >= self.threshold:
                self.strong_speech_frames += 1
            if speech_prob > self.max_speech_prob:
                self.max_speech_prob = speech_prob

        if speech_prob < self.neg_threshold and self.triggered:
            if not self.temp_end:
                self.temp_end = self.current_sample
            if self.current_sample - self.temp_end < self.min_silence_samples:
                return None

            speech_end = self.temp_end + self.speech_pad_samples - self.chunk_size
            frame_ms = (self.chunk_size * 1000.0) / float(self.sample_rate)
            active_speech_ms = round(self.speech_frame_count * frame_ms, 2)
            max_prob = round(self.max_speech_prob, 4)
            mean_prob = round(
                self.speech_prob_sum / max(1, self.speech_frame_count),
                4,
            )
            strong_frames = self.strong_speech_frames

            self.temp_end = 0
            self.triggered = False
            self.speech_frame_count = 0
            self.strong_speech_frames = 0
            self.max_speech_prob = 0.0
            self.speech_prob_sum = 0.0
            self.last_speech_end = int(speech_end)

            # Reject transient non-speech mic clicks/coughs before invoking STT/LLM.
            if active_speech_ms < self.min_speech_ms or (
                strong_frames < 2 and max_prob < max(self.threshold + 0.10, 0.60)
            ):
                return {
                    "cancel": int(speech_end),
                    "reason": "false_speech",
                    "prob": speech_prob,
                    "active_speech_ms": active_speech_ms,
                    "max_prob": max_prob,
                    "mean_prob": mean_prob,
                }

            return {
                "end": int(speech_end),
                "prob": speech_prob,
                "active_speech_ms": active_speech_ms,
                "max_prob": max_prob,
                "mean_prob": mean_prob,
            }

        return None

    def process_frames(
        self, frames: list[np.ndarray]
    ) -> list[tuple[np.ndarray, dict[str, Any] | None]]:
        """Process a batch of aligned frames sequentially in one executor call."""
        return [(frame, self.process_frame(frame)) for frame in frames]


class VADProvider:
    """Shared Silero VAD model wrapper isolating recurrent states per VADSession."""

    def __init__(self, *, cpu_threads: int = 4) -> None:
        from silero_vad import load_silero_vad

        self._lock = threading.Lock()
        self.model = load_silero_vad()
        # silero_vad sets PyTorch threads to 1 on import; restore configured budget.
        if torch.get_num_threads() != cpu_threads:
            torch.set_num_threads(max(1, cpu_threads))

    def warmup(self) -> float:
        """Warm up TorchScript Silero VAD inference on silent frames."""
        start = time.perf_counter()
        dummy = torch.zeros(512, dtype=torch.float32)
        state = None
        context = None
        for _ in range(2):
            _, state, context = self.infer(
                dummy,
                sample_rate=16000,
                model_state=state,
                model_context=context,
            )
        return time.perf_counter() - start

    @torch.inference_mode()
    def infer(
        self,
        frame_tensor: torch.Tensor,
        *,
        sample_rate: int,
        model_state: torch.Tensor | None,
        model_context: torch.Tensor | None,
    ) -> tuple[float, torch.Tensor | None, torch.Tensor | None]:
        """Run one serialized VAD step while preserving caller-isolated LSTM states."""
        with self._lock:
            self.model.reset_states()
            if model_state is not None and hasattr(self.model, "_state"):
                self.model._state = model_state.clone()
            if model_context is not None and hasattr(self.model, "_context"):
                self.model._context = model_context.clone()

            prob = float(self.model(frame_tensor, sample_rate).item())

            next_state = (
                self.model._state.clone()
                if hasattr(self.model, "_state") and torch.is_tensor(self.model._state)
                else None
            )
            next_context = (
                self.model._context.clone()
                if hasattr(self.model, "_context")
                and torch.is_tensor(self.model._context)
                else None
            )
            return prob, next_state, next_context

    def create_session(
        self,
        *,
        sample_rate: int = 16000,
        chunk_size: int = 512,
        threshold: float = 0.5,
        silence_ms: int = 500,
        min_speech_ms: int = 128,
    ) -> VADSession:
        """Create an isolated VADSession for a single WebSocket connection."""
        return VADSession(
            self,
            sample_rate=sample_rate,
            chunk_size=chunk_size,
            threshold=threshold,
            silence_ms=silence_ms,
            min_speech_ms=min_speech_ms,
        )
