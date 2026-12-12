"""Serialized WebSocket connection wrapper and per-session connection registry."""

from __future__ import annotations

import asyncio
import logging
import threading
from typing import Any
from urllib.parse import urlparse
from uuid import UUID

from fastapi import Request, WebSocket
from starlette.websockets import WebSocketDisconnect

from backend.core.config import Settings

logger = logging.getLogger("voice_ai_platform.websocket_manager")

_LOCAL_CLIENT_HOSTS = frozenset({"127.0.0.1", "::1", "localhost", "testclient"})


def validate_ws_origin(websocket: WebSocket, settings: Settings) -> bool:
    """Validate that WebSocket handshakes originate from permitted localhost origins."""
    origin = websocket.headers.get("origin")
    if origin:
        parsed = urlparse(origin.strip())
        normalized = f"{parsed.scheme.lower()}://{parsed.netloc.lower()}".rstrip("/")
        allowed = {item.strip().lower().rstrip("/") for item in settings.WS_ALLOWED_ORIGINS}
        return normalized in allowed

    # Non-browser local clients (e.g., CLI or Starlette TestClient) may omit Origin.
    client_host = websocket.client.host if websocket.client is not None else None
    if client_host is None:
        return True
    return client_host.lower() in _LOCAL_CLIENT_HOSTS


class WebSocketConnection:
    """Thread-safe / coroutine-serialized WebSocket sender for a single session."""

    def __init__(self, session_id: UUID, websocket: WebSocket) -> None:
        self.session_id = session_id
        self.websocket = websocket
        self._send_lock = asyncio.Lock()
        self.closed = False

    async def send_json(self, payload: dict[str, Any]) -> bool:
        """Send a JSON control frame under serialized lock."""
        async with self._send_lock:
            if self.closed:
                return False
            try:
                await self.websocket.send_json(payload)
                return True
            except (WebSocketDisconnect, RuntimeError):
                self.closed = True
                return False

    async def send_bytes(self, data: bytes) -> bool:
        """Send a binary PCM16 frame under serialized lock."""
        async with self._send_lock:
            if self.closed:
                return False
            try:
                await self.websocket.send_bytes(data)
                return True
            except (WebSocketDisconnect, RuntimeError):
                self.closed = True
                return False

    async def send_error(
        self,
        *,
        code: str,
        detail: str,
        turn_id: str | None = None,
        recoverable: bool = True,
    ) -> bool:
        """Send a structured error event without leaking internal details."""
        return await self.send_json(
            {
                "type": "error",
                "session_id": str(self.session_id),
                "turn_id": turn_id,
                "code": code,
                "detail": detail,
                "recoverable": recoverable,
            }
        )


class WebSocketManager:
    """Tracks active WebSocket connections and prevents conflicting per-session sockets."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._connections: dict[UUID, WebSocketConnection] = {}

    def register(
        self,
        session_id: UUID,
        websocket: WebSocket,
    ) -> WebSocketConnection | None:
        """Register a WebSocket connection unless the session already has an active socket."""
        with self._lock:
            if session_id in self._connections:
                return None
            conn = WebSocketConnection(session_id, websocket)
            self._connections[session_id] = conn
            return conn

    def unregister(self, session_id: UUID, conn: WebSocketConnection) -> None:
        """Remove the connection entry on disconnect or cleanup."""
        with self._lock:
            if self._connections.get(session_id) is conn:
                self._connections.pop(session_id, None)
        conn.closed = True

    @property
    def active_count(self) -> int:
        """Return active WebSocket connection count."""
        with self._lock:
            return len(self._connections)


def get_ws_manager(request: Request) -> WebSocketManager:
    """FastAPI dependency returning the application-scoped WebSocketManager."""
    return request.app.state.ws_manager
