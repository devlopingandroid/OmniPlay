
import httpx
import json
import time


class LLMProvider:

    def __init__(
        self,
        model="qwen3:1.7b",
        base_url="http://127.0.0.1:11434",
        context_size=2048
    ):

        self.model = model
        self.url = f"{base_url}/api/chat"
        self.context_size = context_size

        self.client = httpx.Client(
            timeout=120,
            trust_env=False
        )

        self.messages = [
            {
                "role": "system",
                "content": (
                    "You are Ava, a natural voice assistant. "
                    "Answer directly and concisely. "
                    "Prefer answers under 20 words. "
                    "Do not repeat information. "
                    "Avoid emojis and markdown. "
                    "If unsure, say so."
                )
            }
        ]

        self.metrics = {}


    def warmup(self):

        print("Warming up LLM...")

        start = time.perf_counter()

        response = self.client.post(
            self.url,
            json={
                "model": self.model,
                "messages": [
                    {
                        "role": "user",
                        "content": "Hello"
                    }
                ],
                "stream": False,
                "think": False,
                "keep_alive": "15m",
                "options": {
                    "num_ctx": self.context_size,
                    "num_predict": 5
                }
            }
        )

        response.raise_for_status()

        print(
            f"LLM ready in "
            f"{time.perf_counter() - start:.3f}s"
        )


    def stream(self, user_text):

        self.metrics = {}

        user_message = {
            "role": "user",
            "content": user_text
        }

        payload = {
            "model": self.model,
            "messages": self.messages + [user_message],
            "stream": True,
            "think": False,
            "keep_alive": "15m",
            "options": {
                "temperature": 0.3,
                "num_predict": 60,
                "num_ctx": self.context_size
            }
        }

        start = time.perf_counter()
        first_token = None
        full_response = ""
        completed = False

        with self.client.stream(
            "POST",
            self.url,
            json=payload
        ) as response:

            response.raise_for_status()

            for line in response.iter_lines():

                if not line:
                    continue

                chunk = json.loads(line)

                if chunk.get("error"):
                    raise RuntimeError(chunk["error"])

                text = chunk.get(
                    "message", {}
                ).get("content", "")

                if text:

                    if first_token is None:
                        first_token = (
                            time.perf_counter() - start
                        )

                    full_response += text

                    yield text

                if chunk.get("done"):

                    completed = True

                    self.metrics = {
                        "ttft": first_token,
                        "total_latency": (
                            time.perf_counter() - start
                        ),
                        "tokens": chunk.get(
                            "eval_count", 0
                        )
                    }

                    break

        if not completed:
            raise RuntimeError(
                "LLM stream ended unexpectedly."
            )

        if full_response.strip():

            self.messages.append(user_message)

            self.messages.append({
                "role": "assistant",
                "content": full_response
            })

            # Retain system prompt + last 5 exchanges
            self.messages = (
                self.messages[:1]
                + self.messages[1:][-10:]
            )


    def reset_memory(self):

        self.messages = self.messages[:1]


    def close(self):

        self.client.close()
