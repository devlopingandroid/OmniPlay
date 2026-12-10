
import httpx
import json
import time

URL = "http://localhost:11434/api/chat"
MODEL = "qwen3:1.7b"

user_input = input("You: ")

payload = {
    "model": MODEL,
    "messages": [
        {
            "role": "system",
            "content": (
                "You are a friendly voice assistant. "
                "Give short, accurate and natural answers. "
                "If you are unsure, say so. "
                "Do not use markdown."
            )
        },
        {
            "role": "user",
            "content": user_input
        }
    ],
    "stream": True,
    "think": False,
    "keep_alive": "15m",
    "options": {
        "temperature": 0.3,
        "num_predict": 80
    }
}

start = time.perf_counter()
first_token_time = None
full_response = ""
metrics = {}

print("Agent: ", end="", flush=True)

with httpx.stream(
    "POST",
    URL,
    json=payload,
    timeout=120
) as response:

    response.raise_for_status()

    for line in response.iter_lines():

        if not line:
            continue

        chunk = json.loads(line)

        text = chunk.get("message", {}).get("content", "")

        if text:
            if first_token_time is None:
                first_token_time = time.perf_counter() - start

            print(text, end="", flush=True)
            full_response += text

        if chunk.get("done"):
            metrics = chunk
            break

total_time = time.perf_counter() - start

print("\n\n--- Performance Metrics ---")

if first_token_time is not None:
    print(f"TTFT: {first_token_time:.2f} seconds")

print(f"Total latency: {total_time:.2f} seconds")

load_time = metrics.get("load_duration", 0) / 1e9
prompt_time = metrics.get("prompt_eval_duration", 0) / 1e9
generation_time = metrics.get("eval_duration", 0) / 1e9
tokens = metrics.get("eval_count", 0)

print(f"Model loading: {load_time:.3f} seconds")
print(f"Prompt processing: {prompt_time:.3f} seconds")
print(f"Generation time: {generation_time:.3f} seconds")
print(f"Generated tokens: {tokens}")

if generation_time > 0:
    print(f"Speed: {tokens / generation_time:.2f} tokens/sec")
