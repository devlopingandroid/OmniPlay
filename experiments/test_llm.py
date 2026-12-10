import httpx

URL = "http://localhost:11434/api/chat"

payload = {
    "model": "qwen3:1.7b",
    "messages": [
        {
            "role": "user",
            "content": "What is software engineering?"
        }
    ],
    "stream": False,
    "think": False
}

response = httpx.post(URL, json=payload, timeout=120)

response.raise_for_status()

data = response.json()

print(data["message"]["content"])