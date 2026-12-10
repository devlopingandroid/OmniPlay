
import time
import torch
import numpy as np
import sounddevice as sd

from collections import deque
from silero_vad import load_silero_vad, VADIterator


class AudioEngine:

    def __init__(
        self,
        sample_rate=16000,
        chunk_size=512,
        threshold=0.5,
        silence_ms=600,
        max_wait=15,
        max_speech=30
    ):

        self.sample_rate = sample_rate
        self.chunk_size = chunk_size
        self.max_wait = max_wait
        self.max_speech = max_speech

        print("Initializing audio engine...")

        self.model = load_silero_vad()

        self.vad = VADIterator(
            self.model,
            threshold=threshold,
            sampling_rate=sample_rate,
            min_silence_duration_ms=silence_ms
        )

    def record(self):

        self.vad.reset_states()

        frames = []
        pre_buffer = deque(maxlen=10)

        speech_started = False
        speech_start = None

        print("\n[LISTENING]")

        start = time.perf_counter()

        with sd.InputStream(
            samplerate=self.sample_rate,
            blocksize=self.chunk_size,
            channels=1,
            dtype="float32"
        ) as stream:

            while True:

                chunk, overflowed = stream.read(
                    self.chunk_size
                )

                if overflowed:
                    print("Audio input overflow")

                audio = chunk.flatten()

                event = self.vad(
                    torch.from_numpy(audio)
                )

                now = time.perf_counter()

                if not speech_started:

                    pre_buffer.append(audio.copy())

                    if event and "start" in event:

                        speech_started = True
                        speech_start = now

                        frames.extend(pre_buffer)

                        print("[SPEECH DETECTED]")

                    elif now - start > self.max_wait:

                        return None

                else:

                    frames.append(audio.copy())

                    if event and "end" in event:

                        print("[SPEECH ENDED]")
                        break

                    if now - speech_start > self.max_speech:

                        print("[RECORDING LIMIT]")
                        break

        if not frames:
            return None

        return np.concatenate(frames)

    def play(self, audio, sample_rate=24000):

        print("[SPEAKING]")

        sd.play(audio, sample_rate)
        sd.wait()
