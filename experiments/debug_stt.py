import sounddevice as sd
import numpy as np
import time
from faster_whisper import WhisperModel

SAMPLE_RATE = 16000
DURATION = 10

print("Loading Whisper model...")

model = WhisperModel(
    "small",
    device="cpu",
    compute_type="int8",
    cpu_threads=4
)

print("Model ready!")

while True:

    command = input("\nPress Enter to record or type exit: ")

    if command.lower().strip() == "exit":
        break

    print("Recording for 10 seconds. Speak now...")

    audio = sd.rec(
        int(SAMPLE_RATE * DURATION),
        samplerate=SAMPLE_RATE,
        channels=1,
        dtype="float32"
    )

    sd.wait()

    audio = audio.flatten()

    print("Recording completed.")

    print("Peak amplitude:", np.max(np.abs(audio)))
    print("RMS amplitude:", np.sqrt(np.mean(audio ** 2)))

    print("Playing your recording...")

    sd.play(audio, SAMPLE_RATE)
    sd.wait()

    print("\nTranscribing...")

    start = time.perf_counter()

    segments, info = model.transcribe(
        audio,
        language="en",
        beam_size=5,
        vad_filter=False,
        condition_on_previous_text=False
    )

    transcript = []

    for segment in segments:

        print(
            f"[{segment.start:.2f}s - "
            f"{segment.end:.2f}s] "
            f"{segment.text}"
        )

        transcript.append(segment.text.strip())

    print("\nTranscript:", " ".join(transcript))

    print(
        f"Latency: {time.perf_counter() - start:.3f}s"
    )