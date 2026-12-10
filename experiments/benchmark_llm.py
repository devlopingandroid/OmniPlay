
import httpx
import json
import time
import statistics

URL = "http://127.0.0.1:11434/api/chat"
MODEL = "qwen3:1.7b"

payload = {
    "model": MODEL,
    "messages": [
        {
            "role": "system",
            "content": (
                "You are a voice assistant. "
                "Answer accurately in two short sentences."
            )
        },
        {
            "role": "user",
            "content": "What is software engineering?"
        }
    ],
    "stream": True,
    "think": False,
    "keep_alive": "15m",
    "options": {
        "temperature": 0,
        "num_predict": 80,
        "num_ctx": 2048
    }
}

ttft_results = []
latency_results = []

with httpx.Client(timeout=120, trust_env=False) as client:

    for i in range(6):

        print(f"\n--- Test {i + 1} ---")

        start = time.perf_counter()
        first_token = None
        metrics = {}

        with client.stream(
            "POST",
            URL,
            json=payload
        ) as response:

            response.raise_for_status()

            for line in response.iter_lines():

                if not line:
                    continue

                chunk = json.loads(line)

                text = chunk.get("message", {}).get(
                    "content", ""
                )

                if text and first_token is None:
                    first_token = time.perf_counter() - start

                if chunk.get("done"):
                    metrics = chunk
                    break

        total = time.perf_counter() - start

        if first_token is None:
            print("No generated text received.")
            continue

        print(f"TTFT: {first_token:.3f}s")
        print(f"Total latency: {total:.3f}s")

        for key in [
            "load_duration",
            "prompt_eval_duration",
            "eval_duration",
            "total_duration"
        ]:
            print(f"{key}: {metrics.get(key, 0) / 1e9:.3f}s")

        print("Prompt tokens:", metrics.get("prompt_eval_count"))
        print("Output tokens:", metrics.get("eval_count"))

        # First request is treated as warm-up
        if i > 0:
            ttft_results.append(first_token)
            latency_results.append(total)

print("\n--- Warm Benchmark Summary ---")

if ttft_results:
    print(f"Average TTFT: {statistics.mean(ttft_results):.3f}s")
    print(f"Median TTFT: {statistics.median(ttft_results):.3f}s")
    print(f"Average latency: {statistics.mean(latency_results):.3f}s")
