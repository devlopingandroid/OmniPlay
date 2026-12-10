
import sounddevice as sd
import wave
from pathlib import Path

SAMPLE_RATE = 16000
DURATION = 5
CHANNELS = 1

OUTPUT_FILE = Path("experiments/recording.wav")

print("Recording started. Speak now...")

audio = sd.rec(
    frames=SAMPLE_RATE * DURATION,
    samplerate=SAMPLE_RATE,
    channels=CHANNELS,
    dtype="int16"
)

sd.wait()

print("Recording completed.")

with wave.open(str(OUTPUT_FILE), "wb") as file:

    file.setnchannels(CHANNELS)
    file.setsampwidth(2)
    file.setframerate(SAMPLE_RATE)
    file.writeframes(audio.tobytes())

print("Audio saved:", OUTPUT_FILE)
print("Audio shape:", audio.shape)
print("Audio data type:", audio.dtype)
print("Audio size:", audio.nbytes, "bytes")

print("Playing recorded audio...")

sd.play(audio, SAMPLE_RATE)
sd.wait()

print("Playback completed.")
