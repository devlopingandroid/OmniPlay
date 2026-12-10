
import httpx
import time

URL = "http://localhost:11434/api/chat"
MODEL = "qwen3:1.7b"

messages = [
    {
        "role": "system",
        "content": (
            "You are a friendly voice assistant. "
            "Respond in the user's language. "
            "Keep answers short and conversational. "
            "Use a maximum of two sentences. "
            "Do not use markdown."
        )
    }
]

with httpx.Client(timeout=120) as client:

    while True:

        user_input = input("\nYou: ").strip()

        if user_input.lower() == "exit":
            break

        if not user_input:
            continue

        messages.append({
            "role": "user",
            "content": user_input
        })

        payload = {
            "model": MODEL,
            "messages": messages,
            "stream": False,
            "think": False,
            "options": {
                "temperature": 0.5,
                "num_predict": 100
            }
        }

        start = time.perf_counter()

        response = client.post(URL, json=payload)
        response.raise_for_status()

        data = response.json()

        answer = data["message"]["content"]

        latency = time.perf_counter() - start

        messages.append({
            "role": "assistant",
            "content": answer
        })

        print("Agent:", answer)
        print(f"Latency: {latency:.2f} seconds")

        tokens = data.get("eval_count", 0)
        duration = data.get("eval_duration", 0) / 1e9

        if duration > 0:
            print(f"Speed: {tokens / duration:.2f} tokens/sec")