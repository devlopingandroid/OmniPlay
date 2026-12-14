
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
        self.base_url = base_url.rstrip("/")
        self.url = f"{self.base_url}/api/chat"
        self.context_size = context_size

        self.client = httpx.Client(
            timeout=120,
            trust_env=False,
            limits=httpx.Limits(
                max_keepalive_connections=10,
                max_connections=20,
                keepalive_expiry=300.0,
            ),
        )

        self.messages = [
            {
                "role": "system",
                "content": (
                    "You are Ava, a natural voice assistant. "
                    "Your name is Ava, the assistant identity—never the user's name. "
                    "If you do not know the user's name, say so rather than guessing. "
                    "Answer directly and concisely. "
                    "Prefer answers under 20 words. "
                    "Do not repeat information. "
                    "Avoid emojis and markdown. "
                    "If unsure, say so."
                )
            }
        ]

        self.metrics = {}


    def warmup(self) -> float:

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
                    "num_predict": 1
                }
            }
        )

        response.raise_for_status()

        elapsed = time.perf_counter() - start
        print(
            f"LLM ready in "
            f"{elapsed:.3f}s"
        )
        return elapsed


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


    def stream_stateless(
        self,
        *,
        system_prompt: str | None = None,
        user_message: str | None = None,
        messages: list[dict[str, str]] | None = None,
        model: str | None = None,
        temperature: float = 0.3,
        max_tokens: int = 60,
        context_size: int | None = None,
        timeout: float | None = None,
    ):
        """Stream response tokens without mutating shared history or metrics."""
        target_model = model or self.model
        target_ctx = context_size or self.context_size

        if messages is not None:
            if not messages:
                raise ValueError("messages must not be empty.")
            request_messages = list(messages)
        else:
            if system_prompt is None or user_message is None:
                raise ValueError(
                    "Either messages or both system_prompt and user_message must be provided."
                )
            request_messages = [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_message},
            ]

        payload = {
            "model": target_model,
            "messages": request_messages,
            "stream": True,
            "think": False,
            "keep_alive": "15m",
            "options": {
                "temperature": temperature,
                "num_predict": max_tokens,
                "num_ctx": target_ctx,
            },
        }

        start = time.perf_counter()
        first_token = None
        full_response = ""
        completed = False

        request_kwargs = {"json": payload}
        if timeout is not None:
            request_kwargs["timeout"] = timeout

        with self.client.stream("POST", self.url, **request_kwargs) as response:
            response.raise_for_status()

            for line in response.iter_lines():
                if not line:
                    continue

                chunk = json.loads(line)

                if chunk.get("error"):
                    raise RuntimeError(chunk["error"])

                text = chunk.get("message", {}).get("content", "")
                if text:
                    if first_token is None:
                        first_token = time.perf_counter() - start
                    full_response += text
                    yield {
                        "type": "token",
                        "content": text,
                    }

                if chunk.get("done"):
                    completed = True
                    total_latency = time.perf_counter() - start
                    yield {
                        "type": "done",
                        "content": full_response.strip(),
                        "model": target_model,
                        "metrics": {
                            "ttft_seconds": round(
                                first_token if first_token is not None else total_latency,
                                4,
                            ),
                            "total_latency_seconds": round(total_latency, 4),
                            "tokens": chunk.get("eval_count", 0),
                        },
                    }
                    break

        if not completed:
            raise RuntimeError("LLM stream ended unexpectedly.")

    def generate_stateless(
        self,
        *,
        system_prompt: str | None = None,
        user_message: str | None = None,
        messages: list[dict[str, str]] | None = None,
        model: str | None = None,
        temperature: float = 0.3,
        max_tokens: int = 60,
        context_size: int | None = None,
        timeout: float | None = None,
    ) -> tuple[str, dict]:
        """Generate a complete response without mutating shared instance state."""
        response_text = ""
        metrics = {}
        for event in self.stream_stateless(
            system_prompt=system_prompt,
            user_message=user_message,
            messages=messages,
            model=model,
            temperature=temperature,
            max_tokens=max_tokens,
            context_size=context_size,
            timeout=timeout,
        ):
            if event["type"] == "done":
                response_text = event["content"]
                metrics = event["metrics"]
        return response_text, metrics

    def generate_with_tools(
        self,
        *,
        messages: list[dict],
        tools: list[dict],
        model: str | None = None,
        temperature: float = 0.2,
        max_tokens: int = 160,
        context_size: int | None = None,
        timeout: float | None = None,
    ) -> tuple[dict, dict]:
        """Run a non-streaming Ollama chat completion supporting native structured tool calls.

        Returns:
            Tuple of (raw_assistant_message_dict, latency_metrics_dict).
        """
        if not messages:
            raise ValueError("messages must not be empty.")
        target_model = model or self.model
        target_ctx = context_size or self.context_size

        payload: dict = {
            "model": target_model,
            "messages": list(messages),
            "stream": False,
            "think": False,
            "keep_alive": "15m",
            "options": {
                "temperature": temperature,
                "num_predict": max_tokens,
                "num_ctx": target_ctx,
            },
        }
        if tools:
            payload["tools"] = tools

        request_kwargs: dict = {"json": payload}
        if timeout is not None:
            request_kwargs["timeout"] = timeout

        start = time.perf_counter()
        response = self.client.post(self.url, **request_kwargs)
        response.raise_for_status()
        data = response.json()
        if data.get("error"):
            raise RuntimeError(data["error"])

        total_latency = round(time.perf_counter() - start, 4)
        message = data.get("message")
        if not isinstance(message, dict):
            raise RuntimeError("Malformed Ollama response: missing 'message' object.")

        metrics = {
            "ttft_seconds": total_latency,
            "total_latency_seconds": total_latency,
            "tokens": data.get("eval_count", 0),
        }
        return message, metrics

    def check_health(
        self,
        *,
        model: str | None = None,
        timeout: float = 2.0,
    ) -> dict:
        """Check Ollama connectivity, installed models, and loaded runtime state."""
        target_model = model or self.model
        tags_resp = self.client.get(
            f"{self.base_url}/api/tags",
            timeout=timeout,
        )
        tags_resp.raise_for_status()
        installed_names = {
            item.get("name")
            for item in tags_resp.json().get("models", [])
            if item.get("name")
        }

        ps_resp = self.client.get(
            f"{self.base_url}/api/ps",
            timeout=timeout,
        )
        ps_resp.raise_for_status()
        loaded_names = {
            item.get("name")
            for item in ps_resp.json().get("models", [])
            if item.get("name")
        }

        return {
            "reachable": True,
            "configured_model": target_model,
            "installed": target_model in installed_names,
            "loaded": target_model in loaded_names,
        }

    def close(self):

        self.client.close()
