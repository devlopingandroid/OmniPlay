
import sounddevice as sd
import httpx
import time
from faster_whisper import WhisperModel

SAMPLE_RATE = 16000
DURATION = 5

URL = "http://127.0.0.1:11434/api/chat"
LLM_MODEL = "qwen3:1.7b"

print("Initializing speech recognition...")

stt_model = WhisperModel(
    "base",
    device="cpu",
    compute_type="int8",
    cpu_threads=4
)

messages = [
    {
        "role": "system",
        "content": (
            "You are a friendly voice assistant. "
            "Respond in the user's language. "
            "Give short and accurate answers. "
            "If unsure, say so. "
            "Do not use markdown."
        )
    }
]

print("Voice pipeline ready!")

with httpx.Client(timeout=120, trust_env=False) as client:

    while True:

        command = input(
            "\nPress Enter to speak or type exit: "
        )

        if command.strip().lower() == "exit":
            break

        # STEP 1: RECORD AUDIO

        print("Listening...")

        audio = sd.rec(
            int(SAMPLE_RATE * DURATION),
            samplerate=SAMPLE_RATE,
            channels=1,
            dtype="float32"
        )

        sd.wait()

        pipeline_start = time.perf_counter()

        # STEP 2: SPEECH TO TEXT

        stt_start = time.perf_counter()

        segments, info = stt_model.transcribe(
            audio.flatten(),
            beam_size=3,
            vad_filter=True
        )

        user_text = " ".join(
            segment.text.strip()
            for segment in segments
        ).strip()

        stt_latency = time.perf_counter() - stt_start

        if not user_text:
            print("No speech detected.")
            continue

        print("You:", user_text)

        messages.append({
            "role": "user",
            "content": user_text
        })

        # STEP 3: LLM RESPONSE

        llm_start = time.perf_counter()

        response = client.post(
            URL,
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

        llm_latency = time.perf_counter() - llm_start

        messages.append({
            "role": "assistant",
            "content": answer
        })

        print("Agent:", answer)

        # STEP 4: PERFORMANCE METRICS

        total_latency = time.perf_counter() - pipeline_start

        print("\n--- Performance ---")
        print(f"STT latency: {stt_latency:.3f}s")
        print(f"LLM latency: {llm_latency:.3f}s")
        print(f"Pipeline latency: {total_latency:.3f}s")
        print(f"Detected language: {info.language}")
