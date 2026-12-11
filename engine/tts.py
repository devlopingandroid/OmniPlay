
import io
import time
import numpy as np
import soundfile as sf
import torch

from kokoro import KPipeline


def encode_wav_bytes(audio: np.ndarray, sample_rate: int = 24000) -> bytes:
    """Encode a 1D float32 NumPy waveform into an in-memory PCM-16 WAV byte buffer."""
    buffer = io.BytesIO()
    sf.write(buffer, audio, sample_rate, format="WAV", subtype="PCM_16")
    return buffer.getvalue()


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

        print("Initializing TTS provider...")

        self.pipeline = KPipeline(
            lang_code=language,
            repo_id="hexgrad/Kokoro-82M",
            device=device
        )

        self.metrics = {}


    def warmup(self):

        print("Warming up TTS...")

        start = time.perf_counter()

        for _ in self.stream("Hello."):

            pass

        print(
            f"TTS ready in "
            f"{time.perf_counter() - start:.3f}s"
        )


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
    def synthesize_pcm(
        self,
        text: str,
        *,
        voice: str | None = None,
        speed: float | None = None,
    ) -> tuple[np.ndarray, dict]:
        """Synthesize float32 PCM audio without mutating shared instance state."""
        if not text.strip():
            raise ValueError("Text for speech synthesis must not be empty.")

        target_voice = voice or self.voice
        target_speed = self.speed if speed is None else speed

        start = time.perf_counter()
        first_audio = None
        chunks = []
        total_samples = 0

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

            if first_audio is None:
                first_audio = time.perf_counter() - start

            total_samples += len(chunk)
            chunks.append(chunk)

        if not chunks:
            raise RuntimeError("TTS pipeline produced no audio chunks.")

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
