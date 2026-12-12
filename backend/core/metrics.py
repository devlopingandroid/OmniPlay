"""Structured request-ID logging filter and bounded runtime metrics collector."""

from __future__ import annotations

from collections import Counter, deque
import logging
import math
import threading
import time
from typing import Any

from backend.core.errors import get_current_request_id


class RequestIDLogFilter(logging.Filter):
    """Attach the current correlation `request_id` to every log record."""

    def filter(self, record: logging.LogRecord) -> bool:
        record.request_id = get_current_request_id()
        return True


def configure_structured_logging() -> None:
    """Ensure root logger handlers carry the RequestIDLogFilter cleanly."""
    root = logging.getLogger()
    if not any(isinstance(f, RequestIDLogFilter) for f in root.filters):
        root.addFilter(RequestIDLogFilter())
    for handler in root.handlers:
        if not any(isinstance(f, RequestIDLogFilter) for f in handler.filters):
            handler.addFilter(RequestIDLogFilter())


class _LatencyRingBuffer:
    """Thread-unsafe bounded ring buffer summarizing recent latency observations."""

    def __init__(self, maxlen: int = 500) -> None:
        self._samples: deque[float] = deque(maxlen=maxlen)
        self.count: int = 0
        self.total_seconds: float = 0.0

    def add(self, seconds: float) -> None:
        val = max(0.0, float(seconds))
        self._samples.append(val)
        self.count += 1
        self.total_seconds += val

    def summary(self) -> dict[str, Any]:
        if not self._samples:
            return {"count": self.count, "avg_ms": 0.0, "p95_ms": 0.0, "max_ms": 0.0}
        ordered = sorted(self._samples)
        idx = min(len(ordered) - 1, max(0, math.ceil(0.95 * len(ordered)) - 1))
        avg_ms = (self.total_seconds / self.count) * 1000.0 if self.count else 0.0
        return {
            "count": self.count,
            "avg_ms": round(avg_ms, 2),
            "p95_ms": round(ordered[idx] * 1000.0, 2),
            "max_ms": round(ordered[-1] * 1000.0, 2),
        }


class MetricsCollector:
    """Bounded in-memory operational metrics collector for requests, auth, and inference."""

    def __init__(self, max_route_buckets: int = 200) -> None:
        self._lock = threading.Lock()
        self._started_at = time.monotonic()
        self._max_route_buckets = max_route_buckets
        self.total_requests: int = 0
        self.status_classes: Counter[str] = Counter()
        self.route_counts: Counter[str] = Counter()
        self.auth_failures: int = 0
        self.rate_limit_rejections: int = 0
        self.request_latency = _LatencyRingBuffer()
        self.stage_latencies: dict[str, _LatencyRingBuffer] = {
            "stt": _LatencyRingBuffer(),
            "llm": _LatencyRingBuffer(),
            "tts": _LatencyRingBuffer(),
            "voice_turn": _LatencyRingBuffer(),
        }

    def record_http_request(
        self,
        *,
        method: str,
        route: str,
        status_code: int,
        duration_seconds: float,
    ) -> None:
        """Record an HTTP response status, route, and latency without unbounded growth."""
        status_bucket = f"{status_code // 100}xx"
        route_key = f"{method} {route}"
        with self._lock:
            self.total_requests += 1
            self.status_classes[status_bucket] += 1
            if route_key in self.route_counts or len(self.route_counts) < self._max_route_buckets:
                self.route_counts[route_key] += 1
            if status_code in (401, 403):
                self.auth_failures += 1
            if status_code == 429:
                self.rate_limit_rejections += 1
            self.request_latency.add(duration_seconds)

    def record_stage_latency(self, stage: str, duration_seconds: float) -> None:
        """Record latency for a known inference pipeline stage (`stt`, `llm`, `tts`, `voice_turn`)."""
        with self._lock:
            buf = self.stage_latencies.get(stage)
            if buf is not None:
                buf.add(duration_seconds)

    def record_rate_limit_rejection(self) -> None:
        with self._lock:
            self.rate_limit_rejections += 1

    def snapshot(
        self,
        *,
        active_ws_connections: int,
        in_flight_inference: int,
        max_concurrent_inference: int,
    ) -> dict[str, Any]:
        """Return a JSON-serializable operational metrics snapshot."""
        with self._lock:
            return {
                "uptime_seconds": round(time.monotonic() - self._started_at, 2),
                "requests": {
                    "total": self.total_requests,
                    "by_status_class": dict(self.status_classes),
                    "latency": self.request_latency.summary(),
                    "by_route": dict(self.route_counts.most_common(50)),
                },
                "security": {
                    "auth_failures": self.auth_failures,
                    "rate_limit_rejections": self.rate_limit_rejections,
                },
                "concurrency": {
                    "active_websocket_connections": active_ws_connections,
                    "in_flight_inference": in_flight_inference,
                    "max_concurrent_inference": max_concurrent_inference,
                },
                "inference_stages": {
                    stage: buf.summary()
                    for stage, buf in self.stage_latencies.items()
                },
            }
