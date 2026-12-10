
import time
import httpx
import numpy as np
import sounddevice as sd

from faster_whisper import WhisperModel
from kokoro import KPipeline


# =========================
# CONFIGURATION
# =========================

INPUT_SAMPLE_RATE = 16000
OUTPUT_SAMPLE_RATE = 24000

RECORD_DURATION = 8

LLM_URL = "http://127.0.0.1:11434/api/chat"
LLM_MODEL = "qwen3:1.7b"

VOICE = "af_heart"


# =========================
# INITIALIZE MODELS
# =========================

print("Loading Whisper STT...")

stt_model = WhisperModel(
    "small",
    device="cpu",
    compute_type="int8",
    cpu_threads=4
)

print("Loading Kokoro TTS...")

tts_model = KPipeline(
    lang_code="a",
    repo_id="hexgrad/Kokoro-82M",
    device="cpu"
)

client = httpx.Client(
    timeout=120,
    trust_env=False
)

print("Warming up Qwen...")

response = client.post(
    LLM_URL,
    json={
        "model": LLM_MODEL,
        "messages": [
            {"role": "user", "content": "Hello"}
        ],
        "stream": False,
        "think": False,
        "keep_alive": "15m",
        "options": {
            "num_ctx": 2048,
            "num_predict": 5
        }
    }
)

response.raise_for_status()


# =========================
# CONVERSATION MEMORY
# =========================

messages = [
    {
        "role": "system",
        "content": (
            "You are a friendly voice AI assistant. "
            "Respond in English using one or two short sentences. "
            "Be accurate and conversational. "
            "If unsure, say so. "
            "Do not use markdown."
        )
    }
]


# =========================
# AUDIO CAPTURE
# =========================

def record_audio():

    print("Listening... Speak now.")

    audio = sd.rec(
        int(INPUT_SAMPLE_RATE * RECORD_DURATION),
        samplerate=INPUT_SAMPLE_RATE,
        channels=1,
        dtype="float32"
    )

    sd.wait()

    return audio.flatten()


# =========================
# SPEECH TO TEXT
# =========================

def transcribe_audio(audio):

    segments, info = stt_model.transcribe(
        audio,
        language="en",
        beam_size=5,
        vad_filter=False,
        condition_on_previous_text=False
    )

    text = " ".join(
        segment.text.strip()
        for segment in segments
    )

    return text.strip()


# =========================
# LLM INTELLIGENCE
# =========================

def generate_response(user_text):

    messages.append({
        "role": "user",
        "content": user_text
    })

    response = client.post(
        LLM_URL,
        json={
            "model": LLM_MODEL,
            "messages": messages,
            "stream": False,
            "think": False,
            "keep_alive": "15m",
            "options": {
                "temperature": 0.3,
                "num_predict": 80,
                "num_ctx": 2048
            }
        }
    )

    response.raise_for_status()

    answer = response.json()["message"]["content"]

    messages.append({
        "role": "assistant",
        "content": answer
    })

    # Keep system prompt and last 5 exchanges
    messages[:] = messages[:1] + messages[1:][-10:]

    return answer


# =========================
# TEXT TO SPEECH
# =========================

def generate_speech(text):

    chunks = []

    generator = tts_model(
        text,
        voice=VOICE,
        speed=1.0
    )

    for _, _, audio in generator:

        if audio is not None:

            chunks.append(
                audio.detach().cpu().numpy()
            )

    if not chunks:
        return None

    return np.concatenate(chunks)


# =========================
# AUDIO PLAYBACK
# =========================

def play_audio(audio):

    sd.play(audio, OUTPUT_SAMPLE_RATE)
    sd.wait()


# =========================
# MAIN VOICE ENGINE
# =========================

print("\n================================")
print("LOCAL VOICE AI ASSISTANT READY")
print("================================")

try:

    while True:

        command = input(
            "\nPress Enter to speak or type exit: "
        ).strip().lower()

        if command == "exit":
            break

        audio = record_audio()

        start = time.perf_counter()

        # STT
        stt_start = time.perf_counter()

        user_text = transcribe_audio(audio)

        stt_latency = time.perf_counter() - stt_start

        if not user_text:
            print("No speech detected.")
            continue

        print("You:", user_text)

        # LLM
        llm_start = time.perf_counter()

        answer = generate_response(user_text)

        llm_latency = time.perf_counter() - llm_start

        print("Agent:", answer)

        # TTS
        tts_start = time.perf_counter()

        speech = generate_speech(answer)

        tts_latency = time.perf_counter() - tts_start

        if speech is None:
            print("Speech generation failed.")
            continue

        total_latency = time.perf_counter() - start

        # METRICS
        print("\n--- Voice Engine Performance ---")

        print(f"STT latency: {stt_latency:.3f}s")
        print(f"LLM latency: {llm_latency:.3f}s")
        print(f"TTS latency: {tts_latency:.3f}s")
        print(f"Total processing: {total_latency:.3f}s")

        # PLAYBACK
        print("\nAgent speaking...")

        play_audio(speech)

except KeyboardInterrupt:

    print("\nAssistant stopped.")

finally:

    client.close()
    print("Resources released.")

