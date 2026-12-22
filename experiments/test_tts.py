
import time
import numpy as np
import sounddevice as sd
import soundfile as sf
from kokoro import KPipeline
from pathlib import Path

SAMPLE_RATE = 24000
VOICE = "af_heart"

OUTPUT_FILE = Path(__file__).parent / "generated_voice.wav"

print("Loading Kokoro TTS model...")

start = time.perf_counter()

pipeline = KPipeline(
    lang_code="a",
    device="cpu"
)

print(
    f"Model ready in "
    f"{time.perf_counter() - start:.3f}s"
)

while True:

    text = input("\nEnter text or type exit: ").strip()

    if text.lower() == "exit":
        break

    if not text:
        continue

    print("Generating speech...")

    start = time.perf_counter()
    first_audio_time = None
    audio_chunks = []

    generator = pipeline(
        text,
        voice=VOICE,
        speed=1.0
    )

    for _graphemes, _phonemes, audio in generator:

        if audio is None:
            continue

        if first_audio_time is None:
            first_audio_time = time.perf_counter() - start

        audio = audio.detach().cpu().numpy()

        audio_chunks.append(audio)

    generation_time = time.perf_counter() - start

    if not audio_chunks:
        print("No audio generated.")
        continue

    full_audio = np.concatenate(audio_chunks)

    audio_duration = len(full_audio) / SAMPLE_RATE

    sf.write(
        str(OUTPUT_FILE),
        full_audio,
        SAMPLE_RATE
    )

    print("\n--- TTS Performance ---")
    print(f"First audio chunk: {first_audio_time:.3f}s")
    print(f"Generation latency: {generation_time:.3f}s")
    print(f"Audio duration: {audio_duration:.3f}s")
    print(f"RTF: {generation_time / audio_duration:.3f}")

    print("\nPlaying generated voice...")

    sd.play(full_audio, SAMPLE_RATE)
    sd.wait()

    print("Playback completed.")
