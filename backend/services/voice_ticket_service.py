"""Short-lived single-use in-memory voice connection tickets for WebSocket auth."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
import hashlib
import secrets
import threading
from uuid import UUID


class VoiceTicketError(Exception):
    """Raised when a voice connection ticket is missing, expired, replayed, or mismatched."""


@dataclass(frozen=True)
class VoiceTicketClaims:
    """Validated identity and binding extracted from a consumed voice ticket."""

    user_id: UUID
    session_id: UUID
    agent_id: UUID
    issued_at: datetime
    expires_at: datetime


@dataclass
class _StoredTicket:
    token_digest: str
    claims: VoiceTicketClaims


class VoiceTicketManager:
    """Thread-safe in-memory manager for single-use WebSocket connection tickets.

    Limitation: Tickets are stored in-memory within a single backend process and are not
    shared across multiple workers or persisted across restarts.
    """

    def __init__(self, max_entries: int = 10000) -> None:
        self._lock = threading.Lock()
        self._tickets: dict[str, _StoredTicket] = {}
        self._max_entries = max(100, max_entries)

    @staticmethod
    def _digest(raw_ticket: str) -> str:
        return hashlib.sha256(raw_ticket.encode("utf-8")).hexdigest()

    def _prune_expired_locked(self, now: datetime) -> None:
        expired_keys = [
            key
            for key, entry in self._tickets.items()
            if entry.claims.expires_at <= now
        ]
        for key in expired_keys:
            self._tickets.pop(key, None)

        if len(self._tickets) > self._max_entries:
            overflow = len(self._tickets) - self._max_entries
            oldest = sorted(
                self._tickets.items(), key=lambda item: item[1].claims.expires_at
            )[:overflow]
            for key, _ in oldest:
                self._tickets.pop(key, None)

    def issue_ticket(
        self,
        *,
        user_id: UUID,
        session_id: UUID,
        agent_id: UUID,
        ttl_seconds: int = 60,
    ) -> tuple[str, VoiceTicketClaims]:
        """Issue a single-use ticket bound to user, session, and agent."""
        now = datetime.now(UTC)
        expires_at = now + timedelta(seconds=max(5, int(ttl_seconds)))
        raw_ticket = f"omni_vt_{secrets.token_urlsafe(32)}"
        digest = self._digest(raw_ticket)
        claims = VoiceTicketClaims(
            user_id=user_id,
            session_id=session_id,
            agent_id=agent_id,
            issued_at=now,
            expires_at=expires_at,
        )
        with self._lock:
            self._prune_expired_locked(now)
            self._tickets[digest] = _StoredTicket(token_digest=digest, claims=claims)
        return raw_ticket, claims

    def consume_ticket(
        self,
        *,
        raw_ticket: str,
        session_id: UUID,
    ) -> VoiceTicketClaims:
        """Consume a single-use ticket, enforcing expiry and session binding."""
        candidate = (raw_ticket or "").strip()
        if not candidate.startswith("omni_vt_"):
            raise VoiceTicketError("Invalid voice connection ticket.")

        digest = self._digest(candidate)
        now = datetime.now(UTC)
        with self._lock:
            self._prune_expired_locked(now)
            stored = self._tickets.get(digest)
            if stored is None:
                raise VoiceTicketError("Invalid, expired, or already used voice ticket.")
            if stored.claims.session_id != session_id:
                raise VoiceTicketError("Voice ticket does not match requested session.")
            # Pop only after session check or immediately to prevent brute/cross-session reuse.
            self._tickets.pop(digest, None)
            if stored.claims.expires_at <= now:
                raise VoiceTicketError("Voice ticket has expired.")
            return stored.claims

    def clear(self) -> None:
        """Clear all active tickets during shutdown."""
        with self._lock:
            self._tickets.clear()
