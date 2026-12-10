
import time
import torch
import numpy as np
import sounddevice as sd

from collections import deque
from silero_vad import load_silero_vad, VADIterator

SAMPLE_RATE = 16000
CHUNK_SIZE = 512

SILENCE_MS = 600
THRESHOLD = 0.5
MAX_WAIT = 15
MAX_SPEECH = 30

print("Loading Silero VAD...")

model = load_silero_vad()

vad = VADIterator(
    model,
    threshold=THRESHOLD,
    sampling_rate=SAMPLE_RATE,
    min_silence_duration_ms=SILENCE_MS
)

def record_until_silence():

    vad.reset_states()

    frames = []
    pre_buffer = deque(maxlen=10)

    speech_started = False
    speech_start = None

    print("\nListening... Start speaking.")

    start = time.perf_counter()

    with sd.InputStream(
        samplerate=SAMPLE_RATE,
        blocksize=CHUNK_SIZE,
        channels=1,
        dtype="float32"
    ) as stream:

        while True:

            chunk, overflowed = stream.read(CHUNK_SIZE)

            if overflowed:
                print("Warning: Audio input overflow.")

            audio = chunk.flatten()

            tensor = torch.from_numpy(audio)

            event = vad(tensor)

            now = time.perf_counter()

            if not speech_started:

                pre_buffer.append(audio.copy())

                if event and "start" in event:

                    speech_started = True
                    speech_start = now

                    frames.extend(pre_buffer)

                    print("Speech detected!")

                elif now - start > MAX_WAIT:

                    print("No speech detected.")
                    return None

            else:

                frames.append(audio.copy())

                if event and "end" in event:

                    print("Speech ended!")
                    break

                if now - speech_start > MAX_SPEECH:

                    print("Maximum recording limit reached.")
                    break

    if not frames:
        return None

    return np.concatenate(frames)


while True:

    command = input(
        "\nPress Enter to test or type exit: "
    ).strip().lower()

    if command == "exit":
        break

    audio = record_until_silence()

    if audio is None:
        continue

    print(
        f"Captured duration: "
        f"{len(audio) / SAMPLE_RATE:.2f}s"
    )

    print("Playing captured speech...")

    sd.play(audio, SAMPLE_RATE)
    sd.wait()
