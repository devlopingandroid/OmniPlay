
from faster_whisper import WhisperModel
from pathlib import Path
import time

MODEL_SIZE = "base"
AUDIO_FILE = Path(__file__).parent / "recording.wav"

if not AUDIO_FILE.exists():
    raise FileNotFoundError("Recording not found.")

print("Loading speech recognition model...")

load_start = time.perf_counter()

model = WhisperModel(
    MODEL_SIZE,
    device="cpu",
    compute_type="int8",
    cpu_threads=4
)

load_time = time.perf_counter() - load_start

print(f"Model ready in {load_time:.2f} seconds")

print("\nTranscribing audio...")

start = time.perf_counter()

segments, info = model.transcribe(
    str(AUDIO_FILE),
    beam_size=1,
    language=None,
    task="transcribe",
    vad_filter=True
)

transcript = []

for segment in segments:

    print(
        f"[{segment.start:.2f}s - "
        f"{segment.end:.2f}s] "
        f"{segment.text}"
    )

    transcript.append(segment.text.strip())

full_text = " ".join(transcript)

latency = time.perf_counter() - start

print("\n--- Transcription Results ---")
print("Text:", full_text)
print("Detected language:", info.language)
print(f"Language probability: {info.language_probability:.2%}")
print(f"Audio duration: {info.duration:.2f}s")
print(f"Transcription latency: {latency:.2f}s")

if info.duration > 0:
    rtf = latency / info.duration
    print(f"Real-time factor: {rtf:.3f}")
