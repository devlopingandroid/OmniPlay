"""Locust load testing scenarios for OmniPlay REST API and AI inference endpoints."""

from __future__ import annotations

import io
import math
import os
import struct
import time
import wave

from locust import HttpUser, between, task


def _build_wav_bytes(duration_seconds: float = 0.6, sample_rate: int = 16000) -> bytes:
    """Create a minimal deterministic mono PCM-16 WAV buffer using stdlib only."""
    num_samples = int(duration_seconds * sample_rate)
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        frames = bytearray()
        for i in range(num_samples):
            val = int(4000 * math.sin(2.0 * math.pi * 440.0 * (i / sample_rate)))
            frames.extend(struct.pack("<h", val))
        wf.writeframes(bytes(frames))
    return buf.getvalue()


_SAMPLE_WAV = _build_wav_bytes()


class VoiceAIPlatformUser(HttpUser):
    """Simulated developer/client performing auth, CRUD, and optional inference."""

    wait_time = between(0.2, 0.8)

    def on_start(self) -> None:
        self.email = os.environ.get("OMNIPLAY_TEST_EMAIL", "loadtest@example.com")
        self.password = os.environ.get("OMNIPLAY_TEST_PASSWORD", "LoadTestPass123!")
        self.include_inference = (
            os.environ.get("OMNIPLAY_LOAD_INCLUDE_INFERENCE", "false").lower() == "true"
        )
        self.headers: dict[str, str] = {}
        self.agent_id: str | None = None
        self.session_id: str | None = None

        login_resp = self.client.post(
            "/api/v1/auth/login",
            json={"email": self.email, "password": self.password},
            name="/api/v1/auth/login",
        )
        if login_resp.status_code == 200:
            token = login_resp.json()["access_token"]
            self.headers = {"Authorization": f"Bearer {token}"}
            agent_resp = self.client.post(
                "/api/v1/agents",
                headers=self.headers,
                json={
                    "name": f"LoadAgent-{int(time.time() * 1000) % 100000}",
                    "system_prompt": "Answer concisely in under 12 words.",
                    "max_tokens": 30,
                },
                name="/api/v1/agents [setup]",
            )
            if agent_resp.status_code == 201:
                self.agent_id = agent_resp.json()["id"]
                sess_resp = self.client.post(
                    "/api/v1/sessions",
                    headers=self.headers,
                    json={"agent_id": self.agent_id},
                    name="/api/v1/sessions [setup]",
                )
                if sess_resp.status_code == 201:
                    self.session_id = sess_resp.json()["id"]

    @task(4)
    def health_check(self) -> None:
        self.client.get("/api/v1/health", name="/api/v1/health")

    @task(3)
    def list_agents_and_readiness(self) -> None:
        if not self.headers:
            return
        self.client.get("/api/v1/agents?limit=20", headers=self.headers, name="/api/v1/agents")
        self.client.get("/api/v1/health/ready", headers=self.headers, name="/api/v1/health/ready")

    @task(2)
    def read_session_messages(self) -> None:
        if not self.headers or not self.session_id:
            return
        self.client.get(
            f"/api/v1/sessions/{self.session_id}/messages",
            headers=self.headers,
            name="/api/v1/sessions/{id}/messages",
        )

    @task(1)
    def run_chat_and_tts_inference(self) -> None:
        if not self.include_inference or not self.headers or not self.session_id:
            return
        self.client.post(
            f"/api/v1/sessions/{self.session_id}/chat",
            headers=self.headers,
            json={"message": "Say hello in five words."},
            name="/api/v1/sessions/{id}/chat",
        )
        self.client.post(
            "/api/v1/tts",
            headers=self.headers,
            json={"text": "Hello from load test.", "voice": "af_heart"},
            name="/api/v1/tts",
        )
