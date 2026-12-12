
import io
import time
from huggingface_hub import try_to_load_from_cache
import numpy as np
import soundfile as sf
import torch

from kokoro import KPipeline
from kokoro.model import KModel


def encode_wav_bytes(audio: np.ndarray, sample_rate: int = 24000) -> bytes:
    """Encode a 1D float32 NumPy waveform into an in-memory PCM-16 WAV byte buffer."""
    buffer = io.BytesIO()
    sf.write(buffer, audio, sample_rate, format="WAV", subtype="PCM_16")
    return buffer.getvalue()


def _resolve_cached_kokoro_file(repo_id: str, filename: str) -> str | None:
    """Return local HF cache path when available so initialization avoids network checks."""
    cached = try_to_load_from_cache(repo_id=repo_id, filename=filename)
    if isinstance(cached, str) and cached:
        return cached
    return None


class TTSProvider:

    def __init__(
        self,
        voice="af_heart",
        language="a",
        speed=1.0,
        device="cpu"
    ):

        self.voice = voice
        self.language = language
        self.speed = speed
        self.sample_rate = 24000
        self.device = device
        self.repo_id = "hexgrad/Kokoro-82M"

        print("Initializing TTS provider...")

        cached_config = _resolve_cached_kokoro_file(self.repo_id, "config.json")
        cached_model = _resolve_cached_kokoro_file(self.repo_id, "kokoro-v1_0.pth")

        if cached_config and cached_model:
            kmodel = KModel(
                repo_id=self.repo_id,
                config=cached_config,
                model=cached_model,
            ).to(device).eval()
            self.pipeline = KPipeline(
                lang_code=language,
                repo_id=self.repo_id,
                model=kmodel,
                device=device,
            )
        else:
            self.pipeline = KPipeline(
                lang_code=language,
                repo_id=self.repo_id,
                device=device,
            )

        # Preload default voice tensor from local cache if available.
        cached_voice = _resolve_cached_kokoro_file(self.repo_id, f"voices/{voice}.pt")
        if cached_voice:
            self.pipeline.voices[voice] = torch.load(cached_voice, weights_only=True)

        self.metrics = {}


    def warmup(self) -> float:

        print("Warming up TTS...")

        start = time.perf_counter()

        for _ in self.stream_pcm("Hello.", voice=self.voice, speed=self.speed):
            pass

        elapsed = time.perf_counter() - start
        print(
            f"TTS ready in "
            f"{elapsed:.3f}s"
        )
        return elapsed


    @torch.inference_mode()
    def stream(self, text):

        self.metrics = {}

        if not text.strip():
            return

        start = time.perf_counter()

        first_audio = None
        total_samples = 0

        generator = self.pipeline(
            text,
            voice=self.voice,
            speed=self.speed
        )

        for _, _, audio in generator:

            if audio is None:
                continue

            chunk = (
                audio.detach()
                .cpu()
                .numpy()
                .astype(np.float32)
                .flatten()
            )

            if chunk.size == 0:
                continue

            if first_audio is None:

                first_audio = (
                    time.perf_counter() - start
                )

            total_samples += len(chunk)

            yield chunk

        total_time = time.perf_counter() - start

        duration = total_samples / self.sample_rate

        self.metrics = {
            "first_audio_latency": first_audio,
            "total_latency": total_time,
            "audio_duration": duration,
            "rtf": (
                total_time / duration
                if duration > 0 else None
            )
        }


    def generate(self, text):

        chunks = list(self.stream(text))

        if not chunks:
            return None

        return np.concatenate(chunks)

    @torch.inference_mode()
    def stream_pcm(
        self,
        text: str,
        *,
        voice: str | None = None,
        speed: float | None = None,
    ):
        """Yield float32 PCM chunks and per-chunk timing without mutating shared state."""
        if not text.strip():
            raise ValueError("Text for speech synthesis must not be empty.")

        target_voice = voice or self.voice
        target_speed = self.speed if speed is None else speed

        start = time.perf_counter()
        last_chunk_at = start
        first_audio = None
        chunk_index = 0

        generator = self.pipeline(
            text,
            voice=target_voice,
            speed=target_speed,
        )

        for _, _, audio in generator:
            if audio is None:
                continue

            chunk = (
                audio.detach()
                .cpu()
                .numpy()
                .astype(np.float32)
                .flatten()
            )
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
            raise RuntimeError("TTS pipeline produced no audio chunks.")

    @torch.inference_mode()
    def synthesize_pcm(
        self,
        text: str,
        *,
        voice: str | None = None,
        speed: float | None = None,
    ) -> tuple[np.ndarray, dict]:
        """Synthesize float32 PCM audio without mutating shared instance state."""
        start = time.perf_counter()
        first_audio = None
        chunks = []
        total_samples = 0

        for chunk, chunk_metrics in self.stream_pcm(text, voice=voice, speed=speed):
            if first_audio is None:
                first_audio = chunk_metrics["first_audio_latency_seconds"]
            total_samples += len(chunk)
            chunks.append(chunk)

        full_audio = np.concatenate(chunks)
        total_time = time.perf_counter() - start
        audio_duration = total_samples / self.sample_rate

        metrics = {
            "first_audio_latency_seconds": round(
                first_audio if first_audio is not None else total_time,
                4,
            ),
            "processing_time_seconds": round(total_time, 4),
            "audio_duration_seconds": round(audio_duration, 4),
            "sample_rate": self.sample_rate,
        }
        return full_audio, metrics
