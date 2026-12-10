"""Continuous, VAD-triggered local voice AI assistant."""

import time
import httpx
import numpy as np

from faster_whisper import WhisperModel
from kokoro import KPipeline

from engine.audio import AudioEngine


# =========================
# CONFIGURATION
# =========================

INPUT_SAMPLE_RATE = 16000
OUTPUT_SAMPLE_RATE = 24000
CHUNK_SIZE = 512
VAD_THRESHOLD = 0.5
SILENCE_DURATION_MS = 600
MAX_SPEECH_DURATION = 30
MAX_WAIT_DURATION = 15

STT_MODEL_SIZE = "small"
STT_DEVICE = "cpu"
STT_COMPUTE_TYPE = "int8"
STT_CPU_THREADS = 4

LLM_URL = "http://127.0.0.1:11434/api/chat"
LLM_MODEL = "qwen3:1.7b"

TTS_LANG_CODE = "a"
TTS_REPO_ID = "hexgrad/Kokoro-82M"
TTS_DEVICE = "cpu"
VOICE = "af_heart"

SYSTEM_PROMPT = (
    "You are a friendly voice AI assistant. "
    "Respond in English using one or two short sentences. "
    "Be accurate and conversational. "
    "If unsure, say so. "
    "Do not use markdown."
)


# =========================
# INITIALIZATION
# =========================

def create_conversation_memory() -> list[dict[str, str]]:
    """Create initial conversation history with the system prompt."""
    return [
        {
            "role": "system",
            "content": SYSTEM_PROMPT,
        }
    ]


def warm_up_llm(client: httpx.Client) -> None:
    """Warm up the local Ollama model so the first turn has low latency."""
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
                "num_predict": 5,
            },
        },
    )

    response.raise_for_status()


# =========================
# SPEECH TO TEXT
# =========================

def transcribe_audio(stt_model: WhisperModel, audio: np.ndarray) -> str:
    """Transcribe in-memory float32 audio directly with Faster Whisper."""
    segments, _ = stt_model.transcribe(
        audio,
        language="en",
        beam_size=5,
        vad_filter=False,
        condition_on_previous_text=False,
    )

    text = " ".join(
        segment.text.strip()
        for segment in segments
    )

    return text.strip()


# =========================
# LLM INTELLIGENCE
# =========================

def generate_response(
    client: httpx.Client,
    messages: list[dict[str, str]],
    user_text: str,
) -> str:
    """Generate a conversational reply while preserving bounded history."""
    request_messages = messages + [
        {
            "role": "user",
            "content": user_text,
        }
    ]

    response = client.post(
        LLM_URL,
        json={
            "model": LLM_MODEL,
            "messages": request_messages,
            "stream": False,
            "think": False,
            "keep_alive": "15m",
            "options": {
                "temperature": 0.3,
                "num_predict": 80,
                "num_ctx": 2048,
            },
        },
    )

    response.raise_for_status()

    answer = response.json()["message"]["content"].strip()

    messages.append({
        "role": "user",
        "content": user_text,
    })
    messages.append({
        "role": "assistant",
        "content": answer,
    })

    # Keep system prompt and last 5 exchanges
    messages[:] = messages[:1] + messages[1:][-10:]

    return answer


# =========================
# TEXT TO SPEECH
# =========================

def generate_speech(
    tts_model: KPipeline,
    text: str,
) -> np.ndarray | None:
    """Synthesize speech audio from text using Kokoro TTS."""
    chunks = []

    generator = tts_model(
        text,
        voice=VOICE,
        speed=1.0,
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
# MAIN VOICE ENGINE
# =========================

def main() -> None:
    """Initialize audio engine, local AI models, and run the continuous loop."""
    audio_engine = AudioEngine(
        sample_rate=INPUT_SAMPLE_RATE,
        chunk_size=CHUNK_SIZE,
        threshold=VAD_THRESHOLD,
        silence_ms=SILENCE_DURATION_MS,
        max_wait=MAX_WAIT_DURATION,
        max_speech=MAX_SPEECH_DURATION,
    )

    print("Loading Whisper STT...")
    stt_model = WhisperModel(
        STT_MODEL_SIZE,
        device=STT_DEVICE,
        compute_type=STT_COMPUTE_TYPE,
        cpu_threads=STT_CPU_THREADS,
    )

    print("Loading Kokoro TTS...")
    tts_model = KPipeline(
        lang_code=TTS_LANG_CODE,
        repo_id=TTS_REPO_ID,
        device=TTS_DEVICE,
    )

    client = httpx.Client(
        timeout=120,
        trust_env=False,
    )

    messages = create_conversation_memory()

    try:
        warm_up_llm(client)

        print("\n===========================================")
        print("CONTINUOUS LOCAL VOICE AI ASSISTANT READY")
        print("Press Ctrl+C to exit.")
        print("===========================================")

        while True:
            audio = audio_engine.record()

            if audio is None or audio.size == 0:
                continue

            audio_duration = len(audio) / INPUT_SAMPLE_RATE

            start = time.perf_counter()

            # STT
            print("[TRANSCRIBING]")
            stt_start = time.perf_counter()
            user_text = transcribe_audio(stt_model, audio)
            stt_latency = time.perf_counter() - stt_start

            if not user_text:
                print("No speech recognized.")
                continue

            print("You:", user_text)

            # LLM
            print("[THINKING]")
            llm_start = time.perf_counter()
            answer = generate_response(client, messages, user_text)
            llm_latency = time.perf_counter() - llm_start

            if not answer:
                print("Empty response from model.")
                continue

            print("Agent:", answer)

            # TTS
            tts_start = time.perf_counter()
            speech = generate_speech(tts_model, answer)
            tts_latency = time.perf_counter() - tts_start

            if speech is None or speech.size == 0:
                print("Speech generation failed.")
                continue

            total_latency = time.perf_counter() - start

            # METRICS
            print("\n--- Voice Engine Performance ---")
            print(f"Captured audio duration: {audio_duration:.3f}s")
            print(f"STT latency: {stt_latency:.3f}s")
            print(f"LLM latency: {llm_latency:.3f}s")
            print(f"TTS latency: {tts_latency:.3f}s")
            print(f"Total processing: {total_latency:.3f}s")

            # PLAYBACK (half-duplex: blocks until playback completes)
            print()
            audio_engine.play(speech, OUTPUT_SAMPLE_RATE)

    except KeyboardInterrupt:
        print("\nAssistant stopped.")

    finally:
        client.close()
        print("Resources released.")


if __name__ == "__main__":
    main()
