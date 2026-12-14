"""Real-time WebSocket voice streaming endpoint (`WS /ws/voice/{session_id}`)."""

from __future__ import annotations

import asyncio
import json
import logging
import threading
import time
from uuid import UUID, uuid4

from fastapi import APIRouter, Depends, WebSocket
from pydantic import ValidationError
from sqlalchemy.orm import Session
from starlette.websockets import WebSocketDisconnect

from backend.core.database import get_db
from backend.core.rate_limiter import InMemoryRateLimiter, extract_client_ip
from backend.schemas.websocket import ClientControlMessage
from backend.services.audio_buffer import (
    AudioBufferOverflowError,
    MalformedAudioFrameError,
    StreamingAudioBuffer,
)
from backend.services.llm_service import InactiveAgentError, UnsupportedAgentConfigError
from backend.services.model_manager import ModelInitializationError, ModelManager
from backend.services.realtime_voice_service import execute_realtime_voice_turn
from backend.services.session_service import (
    InvalidSessionStateError,
    SessionBusyError,
    SessionLockManager,
    SessionNotFoundError,
    SessionServiceError,
    end_session,
    get_session_by_id,
)
from backend.services.voice_service import validate_agent_voice_pipeline_config
from backend.services.voice_ticket_service import VoiceTicketError, VoiceTicketManager
from backend.services.websocket_manager import (
    WebSocketManager,
    validate_ws_origin,
)

logger = logging.getLogger("voice_ai_platform.routes.websocket")

router = APIRouter(tags=["WebSocket"])

_WS_AUTH_TIMEOUT_SECONDS = 5.0


def _validate_handshake_session(
    db: Session,
    session_id: UUID,
    model_manager: ModelManager,
    *,
    owner_id: UUID,
):
    from backend.services.conversation_service import _extract_session_snapshot

    session_obj = get_session_by_id(db, session_id, owner_id=owner_id)
    if session_obj.status != "active":
        raise InvalidSessionStateError(
            f"Session is '{session_obj.status}' and cannot stream voice."
        )
    snapshot = _extract_session_snapshot(session_obj, model_manager.settings)
    validate_agent_voice_pipeline_config(snapshot, model_manager.settings)
    db_bind = db.get_bind()
    db.rollback()
    db.close()
    return snapshot, db_bind


@router.websocket("/ws/voice/{session_id}")
async def voice_websocket_endpoint(
    websocket: WebSocket,
    session_id: str,
    db: Session = Depends(get_db),
) -> None:
    """Persistent half-duplex WebSocket endpoint for real-time voice conversations."""
    model_manager: ModelManager = websocket.app.state.model_manager
    lock_manager: SessionLockManager = websocket.app.state.session_lock_manager
    ws_manager: WebSocketManager = websocket.app.state.ws_manager
    ticket_manager: VoiceTicketManager | None = getattr(
        websocket.app.state, "voice_ticket_manager", None
    )
    rate_limiter: InMemoryRateLimiter | None = getattr(
        websocket.app.state, "rate_limiter", None
    )
    settings = model_manager.settings

    if not validate_ws_origin(websocket, settings):
        db.close()
        await websocket.close(code=1008, reason="Origin not permitted.")
        return

    client_ip = extract_client_ip(
        direct_host=websocket.client.host if websocket.client is not None else None,
        x_forwarded_for=websocket.headers.get("X-Forwarded-For"),
        trust_proxy_headers=settings.TRUST_PROXY_HEADERS,
    )
    if settings.RATE_LIMIT_ENABLED and rate_limiter is not None:
        ws_conn_limit = rate_limiter.check(
            f"ws_connect:{client_ip}",
            limit=settings.RATE_LIMIT_WS_CONNECT_PER_MINUTE,
            window_seconds=60.0,
        )
        if not ws_conn_limit.allowed:
            db.close()
            await websocket.close(code=1008, reason="WebSocket connection rate limit exceeded.")
            return

    if ws_manager.active_count >= settings.RATE_LIMIT_WS_MAX_CONCURRENT_SESSIONS:
        db.close()
        await websocket.close(code=1013, reason="Maximum concurrent WebSocket sessions reached.")
        return

    try:
        parsed_session_id = UUID(session_id)
    except ValueError:
        db.close()
        await websocket.close(code=1008, reason="Invalid session UUID.")
        return

    if ticket_manager is None:
        db.close()
        await websocket.close(code=1011, reason="Authentication service unavailable.")
        return

    await websocket.accept()

    # Authenticate client via single-use ticket before enabling any audio or session data.
    try:
        first_msg = await asyncio.wait_for(
            websocket.receive(),
            timeout=_WS_AUTH_TIMEOUT_SECONDS,
        )
    except TimeoutError:
        db.close()
        await websocket.send_json(
            {
                "type": "error",
                "session_id": str(parsed_session_id),
                "turn_id": None,
                "code": "auth_timeout",
                "detail": "Authentication message not received within timeout.",
                "recoverable": False,
            }
        )
        await websocket.close(code=1008, reason="Authentication timeout.")
        return
    except WebSocketDisconnect:
        db.close()
        return

    if first_msg.get("type") == "websocket.disconnect":
        db.close()
        return

    auth_text = first_msg.get("text")
    if not auth_text:
        db.close()
        await websocket.send_json(
            {
                "type": "error",
                "session_id": str(parsed_session_id),
                "turn_id": None,
                "code": "unauthorized",
                "detail": "First WebSocket frame must be an auth JSON message.",
                "recoverable": False,
            }
        )
        await websocket.close(code=1008, reason="Authentication required.")
        return

    try:
        auth_ctrl = ClientControlMessage.model_validate(json.loads(auth_text))
        if auth_ctrl.type != "auth" or not auth_ctrl.ticket:
            raise ValueError("Missing auth ticket.")
        claims = ticket_manager.consume_ticket(
            raw_ticket=auth_ctrl.ticket,
            session_id=parsed_session_id,
        )
    except (json.JSONDecodeError, ValidationError, ValueError, VoiceTicketError) as exc:
        db.close()
        await websocket.send_json(
            {
                "type": "error",
                "session_id": str(parsed_session_id),
                "turn_id": None,
                "code": "unauthorized",
                "detail": str(exc) if isinstance(exc, VoiceTicketError) else "Invalid authentication payload.",
                "recoverable": False,
            }
        )
        await websocket.close(code=1008, reason="Authentication failed.")
        return

    try:
        snapshot, db_bind = _validate_handshake_session(
            db,
            parsed_session_id,
            model_manager,
            owner_id=claims.user_id,
        )
        if snapshot.id != claims.agent_id:
            raise InvalidSessionStateError("Session agent binding mismatch.")
    except (
        SessionNotFoundError,
        InvalidSessionStateError,
        InactiveAgentError,
        UnsupportedAgentConfigError,
        SessionServiceError,
    ) as exc:
        db.close()
        await websocket.send_json(
            {
                "type": "error",
                "session_id": str(parsed_session_id),
                "turn_id": None,
                "code": "session_unavailable",
                "detail": str(exc),
                "recoverable": False,
            }
        )
        await websocket.close(code=1008)
        return

    conn = ws_manager.register(parsed_session_id, websocket)
    if conn is None:
        await websocket.send_json(
            {
                "type": "error",
                "session_id": str(parsed_session_id),
                "turn_id": None,
                "code": "session_conflict",
                "detail": "Another WebSocket connection is already active for this session.",
                "recoverable": False,
            }
        )
        await websocket.close(code=1008)
        return

    audio_buffer = StreamingAudioBuffer(
        sample_rate=settings.AUDIO_SAMPLE_RATE,
        frame_size=settings.VAD_CHUNK_SIZE,
        pre_buffer_frames=settings.VAD_PRE_BUFFER_FRAMES,
        max_utterance_seconds=settings.VAD_MAX_SPEECH_SECONDS,
    )
    vad_session = None
    vad_init_lock = asyncio.Lock()
    active_turn_task: asyncio.Task | None = None
    active_cancel_event: threading.Event | None = None
    waiting_for_playback = False
    playback_ack_received = False
    playback_wait_started_at: float | None = None
    accepting_audio = True
    current_turn_id: str | None = None
    connection_started_at = time.monotonic()

    async def _ensure_vad():
        nonlocal vad_session
        if vad_session is not None:
            return vad_session
        async with vad_init_lock:
            if vad_session is not None:
                return vad_session
            loop = asyncio.get_running_loop()
            provider = await loop.run_in_executor(None, model_manager.get_vad)
            vad_session = provider.create_session(
                sample_rate=settings.AUDIO_SAMPLE_RATE,
                chunk_size=settings.VAD_CHUNK_SIZE,
                threshold=settings.VAD_THRESHOLD,
                silence_ms=settings.VAD_SILENCE_MS,
                min_speech_ms=settings.VAD_MIN_SPEECH_MS,
            )
            return vad_session

    async def _resume_listening() -> None:
        nonlocal accepting_audio, waiting_for_playback, playback_ack_received, playback_wait_started_at, current_turn_id
        audio_buffer.reset_turn()
        if vad_session is not None:
            vad_session.reset()
        waiting_for_playback = False
        playback_ack_received = False
        playback_wait_started_at = None
        current_turn_id = None
        accepting_audio = True
        await conn.send_json(
            {
                "type": "listening",
                "session_id": str(parsed_session_id),
                "state": "listening",
            }
        )

    async def _run_turn_bg(
        turn_id: str,
        utterance: object,
        buffer_seconds: float,
        endpoint_delay_ms: float,
        cancel_ev: threading.Event,
    ) -> None:
        nonlocal waiting_for_playback, playback_ack_received, playback_wait_started_at
        try:
            streamed_audio = await execute_realtime_voice_turn(
                conn=conn,
                session_id=parsed_session_id,
                turn_id=turn_id,
                utterance_audio=utterance,  # type: ignore[arg-type]
                audio_buffer_seconds=buffer_seconds,
                endpoint_detection_delay_ms=endpoint_delay_ms,
                db_bind=db_bind,
                model_manager=model_manager,
                lock_manager=lock_manager,
                cancel_event=cancel_ev,
                owner_id=claims.user_id,
            )
            if conn.closed or cancel_ev.is_set():
                return
            if streamed_audio and not playback_ack_received:
                waiting_for_playback = True
                playback_wait_started_at = time.monotonic()
            else:
                await _resume_listening()
        except asyncio.CancelledError:
            cancel_ev.set()
            raise
        except Exception:
            logger.exception("Unhandled error in background WS turn task.")
            if not conn.closed:
                await conn.send_error(
                    code="internal_error",
                    detail="Unexpected failure processing voice turn.",
                    turn_id=turn_id,
                    recoverable=True,
                )
                await _resume_listening()

    try:
        await conn.send_json(
            {
                "type": "ready",
                "session_id": str(parsed_session_id),
                "agent_id": str(snapshot.id),
                "input_audio_format": {
                    "encoding": "pcm_s16le",
                    "sample_rate": settings.AUDIO_SAMPLE_RATE,
                    "channels": 1,
                    "frame_samples": settings.VAD_CHUNK_SIZE,
                },
                "output_audio_format": {
                    "encoding": "pcm_s16le",
                    "sample_rate": settings.TTS_SAMPLE_RATE,
                    "channels": 1,
                },
                "limits": {
                    "max_frame_bytes": settings.WS_MAX_INCOMING_FRAME_BYTES,
                    "max_utterance_seconds": settings.VAD_MAX_SPEECH_SECONDS,
                    "inactivity_timeout_seconds": settings.WS_INACTIVITY_TIMEOUT_SECONDS,
                    "playback_ack_timeout_seconds": settings.WS_PLAYBACK_ACK_TIMEOUT_SECONDS,
                },
                "rag": {
                    "rag_enabled": bool(snapshot.rag_enabled),
                    "knowledge_response_policy": snapshot.knowledge_response_policy,
                },
                "tools": {
                    "tools_enabled": bool(snapshot.tools_enabled),
                    "tool_execution_policy": snapshot.tool_execution_policy,
                },
            }
        )
        await _resume_listening()

        while not conn.closed:
            if (
                time.monotonic() - connection_started_at
                > settings.WS_MAX_CONNECTION_DURATION_SECONDS
            ):
                await conn.send_error(
                    code="connection_limit_reached",
                    detail="Maximum WebSocket connection duration reached.",
                    recoverable=False,
                )
                await websocket.close(code=1000)
                break

            # Enforce bounded playback acknowledgment timeout if client fails to notify
            if (
                waiting_for_playback
                and playback_wait_started_at is not None
                and time.monotonic() - playback_wait_started_at
                > settings.WS_PLAYBACK_ACK_TIMEOUT_SECONDS
            ):
                await _resume_listening()

            receive_timeout = 1.0 if waiting_for_playback else settings.WS_INACTIVITY_TIMEOUT_SECONDS
            try:
                message = await asyncio.wait_for(
                    websocket.receive(),
                    timeout=receive_timeout,
                )
            except TimeoutError:
                if waiting_for_playback:
                    continue
                await conn.send_error(
                    code="inactivity_timeout",
                    detail="WebSocket connection closed due to inactivity.",
                    recoverable=False,
                )
                await websocket.close(code=1000)
                break

            msg_type = message.get("type")
            if msg_type == "websocket.disconnect":
                break

            text_data = message.get("text")
            if text_data is not None:
                try:
                    raw_json = json.loads(text_data)
                    ctrl = ClientControlMessage.model_validate(raw_json)
                except (json.JSONDecodeError, ValidationError):
                    await conn.send_error(
                        code="invalid_control_message",
                        detail="Malformed or unsupported JSON control event.",
                        recoverable=True,
                    )
                    continue

                if ctrl.type == "ping":
                    await conn.send_json(
                        {
                            "type": "pong",
                            "session_id": str(parsed_session_id),
                        }
                    )
                elif ctrl.type == "playback_done":
                    if (
                        ctrl.turn_id is not None
                        and current_turn_id is not None
                        and ctrl.turn_id != current_turn_id
                    ):
                        continue
                    if waiting_for_playback:
                        await _resume_listening()
                    elif active_turn_task is not None and not active_turn_task.done():
                        playback_ack_received = True
                elif ctrl.type == "start":
                    if active_turn_task is None or active_turn_task.done():
                        await _resume_listening()
                elif ctrl.type == "stop":
                    if active_cancel_event is not None:
                        active_cancel_event.set()
                    if active_turn_task is not None and not active_turn_task.done():
                        await active_turn_task
                    accepting_audio = False
                    waiting_for_playback = False
                    audio_buffer.reset_turn()
                    if vad_session is not None:
                        vad_session.reset()
                elif ctrl.type == "end_session":
                    if active_cancel_event is not None:
                        active_cancel_event.set()
                    if active_turn_task is not None and not active_turn_task.done():
                        await active_turn_task
                    try:
                        from sqlalchemy.orm import sessionmaker

                        sf = sessionmaker(bind=db_bind, autocommit=False, autoflush=False)
                        end_db = sf()
                        try:
                            ended = end_session(
                                end_db,
                                parsed_session_id,
                                owner_id=claims.user_id,
                                target_status=ctrl.status,
                                lock_manager=lock_manager,
                            )
                        finally:
                            end_db.close()
                        await conn.send_json(
                            {
                                "type": "session_ended",
                                "session_id": str(parsed_session_id),
                                "status": ended.status,
                                "ended_at": ended.ended_at.isoformat()
                                if ended.ended_at is not None
                                else None,
                            }
                        )
                        await websocket.close(code=1000)
                        break
                    except (
                        SessionBusyError,
                        InvalidSessionStateError,
                        SessionNotFoundError,
                        SessionServiceError,
                    ) as exc:
                        await conn.send_error(
                            code="end_session_failed",
                            detail=str(exc),
                            recoverable=True,
                        )
                continue

            binary_data = message.get("bytes")
            if binary_data is None:
                continue

            if settings.RATE_LIMIT_ENABLED and rate_limiter is not None:
                frame_decision = rate_limiter.check(
                    f"ws_audio:{parsed_session_id}",
                    limit=settings.RATE_LIMIT_WS_AUDIO_FRAMES_PER_SECOND,
                    window_seconds=1.0,
                )
                if not frame_decision.allowed:
                    await conn.send_error(
                        code="audio_rate_limit_exceeded",
                        detail="Audio frame rate limit exceeded.",
                        recoverable=False,
                    )
                    await websocket.close(code=1008, reason="Audio frame rate limit exceeded.")
                    break

            # Half-duplex guard: ignore mic audio while assistant is processing or speaking.
            if not accepting_audio or waiting_for_playback or (
                active_turn_task is not None and not active_turn_task.done()
            ):
                continue

            try:
                frames = audio_buffer.push_pcm16(
                    binary_data,
                    max_frame_bytes=settings.WS_MAX_INCOMING_FRAME_BYTES,
                )
            except (MalformedAudioFrameError, AudioBufferOverflowError) as exc:
                await conn.send_error(
                    code="invalid_audio_frame",
                    detail=str(exc),
                    recoverable=True,
                )
                audio_buffer.reset_turn()
                continue

            if not frames:
                continue

            try:
                vad = await _ensure_vad()
            except ModelInitializationError as exc:
                await conn.send_error(
                    code="vad_unavailable",
                    detail=str(exc),
                    recoverable=False,
                )
                await websocket.close(code=1011)
                break

            loop = asyncio.get_running_loop()
            if hasattr(vad, "process_frames"):
                frame_events = await loop.run_in_executor(None, vad.process_frames, frames)
            else:
                frame_events = await loop.run_in_executor(
                    None,
                    lambda fs=frames, v=vad: [(f, v.process_frame(f)) for f in fs],
                )

            for frame, event in frame_events:
                if not accepting_audio:
                    break

                if not audio_buffer.speech_active:
                    audio_buffer.record_pre_speech(frame)
                    if event and "start" in event:
                        current_turn_id = str(uuid4())
                        audio_buffer.start_speech()
                        await conn.send_json(
                            {
                                "type": "speech_started",
                                "session_id": str(parsed_session_id),
                                "turn_id": current_turn_id,
                                "state": "recording",
                            }
                        )
                else:
                    max_reached = audio_buffer.append_speech(frame)
                    if event and "cancel" in event and not max_reached:
                        audio_buffer.reset_turn()
                        vad.reset()
                        current_turn_id = None
                        await conn.send_json(
                            {
                                "type": "listening",
                                "session_id": str(parsed_session_id),
                                "state": "listening",
                            }
                        )
                        break
                    if (event and "end" in event) or max_reached:
                        reason = "max_duration" if max_reached and not (event and "end" in event) else "silence"
                        turn_id = current_turn_id or str(uuid4())
                        buffer_seconds = audio_buffer.utterance_duration_seconds
                        utterance = audio_buffer.pop_utterance()
                        vad.reset()
                        accepting_audio = False

                        endpoint_delay_ms = (
                            float(settings.VAD_SILENCE_MS) if reason == "silence" else 0.0
                        )
                        speech_ended_payload = {
                            "type": "speech_ended",
                            "session_id": str(parsed_session_id),
                            "turn_id": turn_id,
                            "reason": reason,
                            "audio_duration_seconds": round(buffer_seconds, 4),
                            "endpoint_detection_delay_ms": endpoint_delay_ms,
                        }
                        if isinstance(event, dict):
                            if "active_speech_ms" in event:
                                speech_ended_payload["active_speech_ms"] = event["active_speech_ms"]
                            if "max_prob" in event:
                                speech_ended_payload["vad_max_prob"] = event["max_prob"]
                        await conn.send_json(speech_ended_payload)

                        active_cancel_event = threading.Event()
                        playback_ack_received = False
                        active_turn_task = asyncio.create_task(
                            _run_turn_bg(
                                turn_id,
                                utterance,
                                buffer_seconds,
                                endpoint_delay_ms,
                                active_cancel_event,
                            )
                        )
                        break

    except WebSocketDisconnect:
        pass
    finally:
        if active_cancel_event is not None:
            active_cancel_event.set()
        if active_turn_task is not None and not active_turn_task.done():
            try:
                await asyncio.wait_for(active_turn_task, timeout=2.0)
            except (TimeoutError, Exception):
                pass
        audio_buffer.reset_turn()
        if vad_session is not None:
            vad_session.reset()
        ws_manager.unregister(parsed_session_id, conn)
