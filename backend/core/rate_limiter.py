"""Bounded in-memory sliding-window rate limiter for REST and WebSocket traffic."""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
import math
import threading
import time

from fastapi import Request

from backend.core.config import Settings


@dataclass(frozen=True)
class RateLimitDecision:
    """Result of evaluating a rate-limit bucket."""

    allowed: bool
    limit: int
    remaining: int
    retry_after_seconds: int = 0


def extract_client_ip(
    *,
    direct_host: str | None,
    x_forwarded_for: str | None,
    trust_proxy_headers: bool,
) -> str:
    """Resolve client IP without trusting X-Forwarded-For unless explicitly enabled."""
    if trust_proxy_headers and x_forwarded_for:
        first_hop = x_forwarded_for.split(",")[0].strip()
        if first_hop:
            return first_hop
    return (direct_host or "").strip() or "unknown"


def get_request_client_ip(request: Request, settings: Settings) -> str:
    """Extract client IP from a FastAPI HTTP request safely."""
    direct = request.client.host if request.client else None
    return extract_client_ip(
        direct_host=direct,
        x_forwarded_for=request.headers.get("X-Forwarded-For"),
        trust_proxy_headers=settings.TRUST_PROXY_HEADERS,
    )


class InMemoryRateLimiter:
    """Thread-safe bounded sliding-window rate limiter.

    Note:
        This limiter enforces quotas within a single backend worker process.
    """

    def __init__(self, *, max_buckets: int = 10000) -> None:
        self._lock = threading.Lock()
        self._buckets: dict[str, deque[float]] = {}
        self._max_buckets = max(100, int(max_buckets))

    def _evict_if_needed_locked(self, now: float, window_seconds: float) -> None:
        if len(self._buckets) < self._max_buckets:
            return
        cutoff = now - window_seconds
        stale_keys = [
            key
            for key, q in self._buckets.items()
            if not q or q[-1] <= cutoff
        ]
        for key in stale_keys:
            self._buckets.pop(key, None)

        if len(self._buckets) >= self._max_buckets:
            # Evict oldest-accessed bucket to keep memory strictly bounded.
            oldest_key = min(
                self._buckets.items(),
                key=lambda item: item[1][-1] if item[1] else 0.0,
            )[0]
            self._buckets.pop(oldest_key, None)

    def check(
        self,
        key: str,
        *,
        limit: int,
        window_seconds: float,
    ) -> RateLimitDecision:
        """Record an event in `key` if under `limit` within `window_seconds`."""
        if limit <= 0:
            return RateLimitDecision(allowed=True, limit=limit, remaining=0)

        now = time.monotonic()
        cutoff = now - window_seconds

        with self._lock:
            self._evict_if_needed_locked(now, window_seconds)
            bucket = self._buckets.get(key)
            if bucket is None:
                bucket = deque()
                self._buckets[key] = bucket

            while bucket and bucket[0] <= cutoff:
                bucket.popleft()

            if len(bucket) >= limit:
                retry_after = max(1, math.ceil(window_seconds - (now - bucket[0])))
                return RateLimitDecision(
                    allowed=False,
                    limit=limit,
                    remaining=0,
                    retry_after_seconds=retry_after,
                )

            bucket.append(now)
            remaining = max(0, limit - len(bucket))
            return RateLimitDecision(
                allowed=True,
                limit=limit,
                remaining=remaining,
                retry_after_seconds=0,
            )

    def bucket_count(self) -> int:
        """Return active tracked bucket count (for diagnostics/tests)."""
        with self._lock:
            return len(self._buckets)

    def clear(self) -> None:
        """Clear all tracked rate-limit buckets."""
        with self._lock:
            self._buckets.clear()
