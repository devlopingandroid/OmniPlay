
import time
import numpy as np
import torch

from kokoro import KPipeline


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
