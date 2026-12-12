"""Connection-scoped PCM16 <-> Float32 conversion and bounded VAD frame buffering."""

from __future__ import annotations

from collections import deque
import numpy as np


class MalformedAudioFrameError(ValueError):
    """Raised when an incoming binary WebSocket audio frame is invalid."""


class AudioBufferOverflowError(ValueError):
    """Raised when incoming audio exceeds bounded buffer capacity."""


def pcm16_le_to_float32(data: bytes, *, max_frame_bytes: int = 65536) -> np.ndarray:
    """Decode signed 16-bit little-endian PCM bytes into normalized float32 [-1, 1]."""
    if not isinstance(data, (bytes, bytearray)) or len(data) == 0:
        raise MalformedAudioFrameError("Binary audio frame must not be empty.")
    if len(data) > max_frame_bytes:
        raise MalformedAudioFrameError(
            f"Binary audio frame ({len(data)} bytes) exceeds {max_frame_bytes} byte limit."
        )
    if len(data) % 2 != 0:
        raise MalformedAudioFrameError(
            "PCM16 binary frame byte length must be a multiple of 2."
        )

    pcm = np.frombuffer(data, dtype="<i2")
    waveform = (pcm.astype(np.float32) / 32768.0)
    if not np.all(np.isfinite(waveform)):
        raise MalformedAudioFrameError("Audio frame contains non-finite samples.")
    return waveform


def float32_to_pcm16_le(audio: np.ndarray) -> bytes:
    """Convert normalized float32 waveform into signed 16-bit little-endian PCM bytes."""
    if audio.size == 0:
        return b""
    clipped = np.clip(np.asarray(audio, dtype=np.float32).flatten(), -1.0, 1.0)
    pcm = (clipped * 32767.0).astype("<i2")
    return pcm.tobytes()


class StreamingAudioBuffer:
    """Reconstructs 512-sample VAD frames and maintains rolling pre-buffer & utterance."""

    def __init__(
        self,
        *,
        sample_rate: int = 16000,
        frame_size: int = 512,
        pre_buffer_frames: int = 10,
        max_utterance_seconds: float = 30.0,
        max_pending_frames: int = 64,
    ) -> None:
        self.sample_rate = sample_rate
        self.frame_size = frame_size
        self.max_utterance_samples = int(sample_rate * max_utterance_seconds)
        self.max_pending_samples = frame_size * max_pending_frames

        self._remainder = np.empty(0, dtype=np.float32)
        self._pre_buffer: deque[np.ndarray] = deque(maxlen=max(1, pre_buffer_frames))
        self._utterance_chunks: list[np.ndarray] = []
        self._utterance_samples = 0
        self.speech_active = False

    @property
    def utterance_duration_seconds(self) -> float:
        """Return currently captured speech duration in seconds."""
        return float(self._utterance_samples) / float(self.sample_rate)

    def push_pcm16(
        self,
        data: bytes,
        *,
        max_frame_bytes: int = 65536,
    ) -> list[np.ndarray]:
        """Decode PCM16 bytes and slice into aligned 512-sample float32 frames."""
        samples = pcm16_le_to_float32(data, max_frame_bytes=max_frame_bytes)
        if self._remainder.size > 0:
            combined = np.concatenate((self._remainder, samples))
        else:
            combined = samples

        if combined.size > self.max_pending_samples:
            raise AudioBufferOverflowError(
                "Pending unaligned audio buffer exceeded capacity."
            )

        frames: list[np.ndarray] = []
        offset = 0
        total = combined.size
        while offset + self.frame_size <= total:
            frames.append(combined[offset : offset + self.frame_size].copy())
            offset += self.frame_size

        self._remainder = combined[offset:].copy() if offset < total else np.empty(0, dtype=np.float32)
        return frames

    def record_pre_speech(self, frame: np.ndarray) -> None:
        """Store a frame into the rolling pre-speech buffer (320 ms default)."""
        self._pre_buffer.append(frame.copy())

    def start_speech(self) -> None:
        """Transition into active speech capture, seeding from the rolling pre-buffer."""
        self.speech_active = True
        self._utterance_chunks.clear()
        self._utterance_samples = 0
        for pre_frame in self._pre_buffer:
            self._append_speech_frame(pre_frame)
        self._pre_buffer.clear()

    def _append_speech_frame(self, frame: np.ndarray) -> None:
        remaining = self.max_utterance_samples - self._utterance_samples
        if remaining <= 0:
            return
        if frame.size > remaining:
            frame = frame[:remaining]
        self._utterance_chunks.append(frame.copy())
        self._utterance_samples += frame.size

    def append_speech(self, frame: np.ndarray) -> bool:
        """Append active speech frame; return True if max utterance duration reached."""
        self._append_speech_frame(frame)
        return self._utterance_samples >= self.max_utterance_samples

    def pop_utterance(self) -> np.ndarray:
        """Return concatenated utterance waveform and reset utterance buffers."""
        if not self._utterance_chunks:
            self.reset_turn()
            return np.empty(0, dtype=np.float32)
        audio = np.concatenate(self._utterance_chunks).astype(np.float32, copy=False)
        self.reset_turn()
        return audio

    def reset_turn(self) -> None:
        """Clear turn-level audio buffers for the next half-duplex listening cycle."""
        self.speech_active = False
        self._utterance_chunks.clear()
        self._utterance_samples = 0
        self._pre_buffer.clear()
        self._remainder = np.empty(0, dtype=np.float32)
