"""REST API endpoints for persistent conversation sessions and stateful inference."""

import logging
from uuid import UUID

from fastapi import (
    APIRouter,
    Body,
    Depends,
    File,
    HTTPException,
    Query,
    Request,
    Response,
    UploadFile,
    status,
)
from fastapi.responses import StreamingResponse
from sqlalchemy.orm import Session

from backend.core.config import Settings, get_settings
from backend.core.database import get_db
from backend.core.dependencies import Principal, get_voice_ticket_manager, require_scopes
from backend.schemas.auth import VoiceTicketResponse
from backend.schemas.message import MessageListResponse, MessageResponse
from backend.schemas.session import (
    SessionChatRequest,
    SessionChatResponse,
    SessionCreate,
    SessionEndRequest,
    SessionListResponse,
    SessionResponse,
    SessionStatus,
)
from backend.services.agent_service import AgentNotFoundError, AgentServiceError
from backend.services.context_manager import ContextOverflowError
from backend.services.conversation_service import (
    execute_session_chat_turn,
    execute_session_voice_turn,
    start_session_chat_stream_async,
)
from backend.services.agent_orchestrator import tool_http_headers_from_metrics
from backend.services.rag_service import rag_http_headers_from_metrics
from backend.services.llm_service import InactiveAgentError, UnsupportedAgentConfigError
from backend.services.model_manager import (
    InferenceCapacityError,
    ModelInitializationError,
    ModelManager,
    ModelUnavailableError,
    get_model_manager,
)
from backend.services.session_service import (
    InvalidSessionStateError,
    SessionBusyError,
    SessionLockManager,
    SessionNotFoundError,
    SessionServiceError,
    create_session,
    end_session,
    get_session_by_id,
    get_session_lock_manager,
    list_session_messages,
    list_sessions,
)
from backend.services.stt_service import (
    UnsupportedLanguageError,
    UploadTooLargeError,
    read_validated_upload,
)
from backend.services.voice_service import (
    EmptyTranscriptionError,
    validate_agent_voice_pipeline_config,
)
from backend.services.voice_ticket_service import VoiceTicketManager
from engine.stt import AudioDurationExceededError, InvalidAudioError

logger = logging.getLogger("voice_ai_platform.routes.sessions")

router = APIRouter(prefix="/sessions", tags=["Sessions"])


@router.post(
    "",
    response_model=SessionResponse,
    status_code=status.HTTP_201_CREATED,
    summary="Create an independent conversation session",
    description=(
        "Create a new `active` conversation session for an existing active agent "
        "and capture an immutable snapshot of the agent's configuration."
    ),
    responses={
        status.HTTP_404_NOT_FOUND: {"description": "Agent not found."},
        status.HTTP_422_UNPROCESSABLE_CONTENT: {
            "description": "Inactive agent, invalid initial status, or unsupported config.",
        },
        status.HTTP_500_INTERNAL_SERVER_ERROR: {"description": "Database failure."},
    },
)
def create_session_endpoint(
    payload: SessionCreate,
    principal: Principal = Depends(require_scopes("sessions:write")),
    db: Session = Depends(get_db),
    settings: Settings = Depends(get_settings),
) -> SessionResponse:
    """Create a new conversation session for an active Voice AI agent."""
    if payload.status != "active":
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
            detail="Newly created sessions must start with status 'active'.",
        )

    try:
        session_obj = create_session(
            db,
            payload.agent_id,
            settings=settings,
            owner_id=principal.user_id,
        )
    except AgentNotFoundError as exc:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Agent not found.",
        ) from exc
    except (InactiveAgentError, UnsupportedAgentConfigError) as exc:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
            detail=str(exc),
        ) from exc
    except (AgentServiceError, SessionServiceError) as exc:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Failed to create conversation session.",
        ) from exc

    return SessionResponse.model_validate(session_obj)


@router.get(
    "",
    response_model=SessionListResponse,
    status_code=status.HTTP_200_OK,
    summary="List conversation sessions",
    description=(
        "Return a paginated list of conversation sessions ordered deterministically "
        "by newest `started_at` first, with optional `agent_id` and `status` filters."
    ),
    responses={
        status.HTTP_422_UNPROCESSABLE_CONTENT: {
            "description": "Invalid pagination or filter parameters.",
        },
        status.HTTP_500_INTERNAL_SERVER_ERROR: {"description": "Database failure."},
    },
)
def list_sessions_endpoint(
    limit: int = Query(default=20, ge=1, le=100),
    offset: int = Query(default=0, ge=0),
    agent_id: UUID | None = Query(default=None, description="Filter by agent UUID."),
    status_filter: SessionStatus | None = Query(
        default=None,
        alias="status",
        description="Filter by session status (active, completed, failed, cancelled).",
    ),
    principal: Principal = Depends(require_scopes("sessions:read")),
    db: Session = Depends(get_db),
) -> SessionListResponse:
    """List paginated conversation sessions."""
    try:
        items, total = list_sessions(
            db,
            owner_id=principal.user_id,
            limit=limit,
            offset=offset,
            agent_id=agent_id,
            status=status_filter,
        )
    except InvalidSessionStateError as exc:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
            detail=str(exc),
        ) from exc
    except SessionServiceError as exc:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Failed to retrieve conversation sessions.",
        ) from exc

    return SessionListResponse(
        items=[SessionResponse.model_validate(item) for item in items],
        total=total,
        limit=limit,
        offset=offset,
    )


@router.get(
    "/{session_id}",
    response_model=SessionResponse,
    status_code=status.HTTP_200_OK,
    summary="Retrieve conversation session details",
    responses={
        status.HTTP_404_NOT_FOUND: {"description": "Session not found."},
        status.HTTP_422_UNPROCESSABLE_CONTENT: {"description": "Invalid UUID."},
        status.HTTP_500_INTERNAL_SERVER_ERROR: {"description": "Database failure."},
    },
)
def get_session_endpoint(
    session_id: UUID,
    principal: Principal = Depends(require_scopes("sessions:read")),
    db: Session = Depends(get_db),
) -> SessionResponse:
    """Retrieve a single conversation session by UUID."""
    try:
        session_obj = get_session_by_id(db, session_id, owner_id=principal.user_id)
    except SessionNotFoundError as exc:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Session not found.",
        ) from exc
    except SessionServiceError as exc:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Failed to retrieve conversation session.",
        ) from exc

    return SessionResponse.model_validate(session_obj)


@router.get(
    "/{session_id}/messages",
    response_model=MessageListResponse,
    status_code=status.HTTP_200_OK,
    summary="Retrieve persisted session message history",
    description=(
        "Return persisted messages for a conversation session in deterministic "
        "chronological order (`sequence_number ASC, created_at ASC, id ASC`)."
    ),
    responses={
        status.HTTP_404_NOT_FOUND: {"description": "Session not found."},
        status.HTTP_422_UNPROCESSABLE_CONTENT: {"description": "Invalid UUID or pagination."},
        status.HTTP_500_INTERNAL_SERVER_ERROR: {"description": "Database failure."},
    },
)
def list_session_messages_endpoint(
    session_id: UUID,
    limit: int = Query(default=50, ge=1, le=200),
    offset: int = Query(default=0, ge=0),
    principal: Principal = Depends(require_scopes("sessions:read")),
    db: Session = Depends(get_db),
) -> MessageListResponse:
    """Retrieve paginated chronological conversation history for a session."""
    try:
        items, total = list_session_messages(
            db,
            session_id,
            owner_id=principal.user_id,
            limit=limit,
            offset=offset,
        )
    except SessionNotFoundError as exc:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Session not found.",
        ) from exc
    except SessionServiceError as exc:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Failed to retrieve session messages.",
        ) from exc

    return MessageListResponse(
        session_id=session_id,
        items=[MessageResponse.model_validate(item) for item in items],
        total=total,
        limit=limit,
        offset=offset,
    )


@router.post(
    "/{session_id}/end",
    response_model=SessionResponse,
    status_code=status.HTTP_200_OK,
    summary="End an active conversation session",
    description=(
        "Transition an active session to `completed` or `cancelled`, setting `ended_at` "
        "and preserving all historical messages. Repeated calls with the same terminal "
        "status are idempotent; conflicting terminal transitions return HTTP 422."
    ),
    responses={
        status.HTTP_404_NOT_FOUND: {"description": "Session not found."},
        status.HTTP_409_CONFLICT: {"description": "Session has an in-flight turn."},
        status.HTTP_422_UNPROCESSABLE_CONTENT: {
            "description": "Invalid terminal status or conflicting state transition.",
        },
        status.HTTP_500_INTERNAL_SERVER_ERROR: {"description": "Database failure."},
    },
)
def end_session_endpoint(
    session_id: UUID,
    payload: SessionEndRequest = Body(default_factory=SessionEndRequest),
    principal: Principal = Depends(require_scopes("sessions:write")),
    db: Session = Depends(get_db),
    lock_manager: SessionLockManager = Depends(get_session_lock_manager),
) -> SessionResponse:
    """End an active conversation session as completed or cancelled."""
    try:
        session_obj = end_session(
            db,
            session_id,
            owner_id=principal.user_id,
            target_status=payload.status,
            lock_manager=lock_manager,
        )
    except SessionNotFoundError as exc:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Session not found.",
        ) from exc
    except SessionBusyError as exc:
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail=str(exc),
        ) from exc
    except InvalidSessionStateError as exc:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
            detail=str(exc),
        ) from exc
    except SessionServiceError as exc:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Failed to end conversation session.",
        ) from exc

    return SessionResponse.model_validate(session_obj)


@router.post(
    "/{session_id}/token",
    response_model=VoiceTicketResponse,
    status_code=status.HTTP_200_OK,
    summary="Issue a short-lived single-use browser voice WebSocket ticket",
    description=(
        "Mint a single-use connection ticket bound to the authenticated owner, "
        "active session, and active agent for `WS /ws/voice/{session_id}`. "
        "This credential is valid only once for WebSocket authentication and cannot "
        "access REST endpoints."
    ),
    responses={
        status.HTTP_404_NOT_FOUND: {"description": "Session not found."},
        status.HTTP_422_UNPROCESSABLE_CONTENT: {
            "description": "Session is ended or associated agent is inactive/invalid.",
        },
    },
)
def issue_session_voice_ticket_endpoint(
    session_id: UUID,
    principal: Principal = Depends(require_scopes("sessions:write", "inference:execute")),
    db: Session = Depends(get_db),
    settings: Settings = Depends(get_settings),
    ticket_manager: VoiceTicketManager = Depends(get_voice_ticket_manager),
) -> VoiceTicketResponse:
    """Issue a short-lived single-use connection ticket for real-time WS voice."""
    from backend.services.conversation_service import _extract_session_snapshot

    try:
        session_obj = get_session_by_id(db, session_id, owner_id=principal.user_id)
        if session_obj.status != "active":
            raise InvalidSessionStateError(
                f"Session is '{session_obj.status}' and cannot accept voice connections."
            )
        snapshot = _extract_session_snapshot(session_obj, settings)
        validate_agent_voice_pipeline_config(snapshot, settings)
    except SessionNotFoundError as exc:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Session not found.",
        ) from exc
    except (
        InvalidSessionStateError,
        InactiveAgentError,
        UnsupportedAgentConfigError,
    ) as exc:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
            detail=str(exc),
        ) from exc
    except SessionServiceError as exc:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Failed to verify session for voice ticket.",
        ) from exc

    raw_ticket, claims = ticket_manager.issue_ticket(
        user_id=principal.user_id,
        session_id=session_obj.id,
        agent_id=snapshot.id,
        ttl_seconds=settings.VOICE_TICKET_EXPIRE_SECONDS,
    )
    return VoiceTicketResponse(
        ticket=raw_ticket,
        session_id=claims.session_id,
        agent_id=claims.agent_id,
        expires_in=settings.VOICE_TICKET_EXPIRE_SECONDS,
        expires_at=claims.expires_at,
    )


@router.post(
    "/{session_id}/chat",
    response_model=SessionChatResponse,
    status_code=status.HTTP_200_OK,
    summary="Send a stateful chat turn within a persistent session",
    description=(
        "Loads bounded conversation history from SQLite, applies the session's "
        "immutable agent snapshot, runs local Ollama inference, and persists both "
        "user and assistant messages on success."
    ),
    responses={
        status.HTTP_404_NOT_FOUND: {"description": "Session not found."},
        status.HTTP_409_CONFLICT: {"description": "Overlapping turn for same session."},
        status.HTTP_422_UNPROCESSABLE_CONTENT: {
            "description": "Ended session, inactive agent, invalid input, or context overflow.",
        },
        status.HTTP_429_TOO_MANY_REQUESTS: {"description": "Inference capacity exceeded."},
        status.HTTP_503_SERVICE_UNAVAILABLE: {"description": "Ollama LLM unavailable."},
        status.HTTP_504_GATEWAY_TIMEOUT: {"description": "LLM inference timed out."},
        status.HTTP_500_INTERNAL_SERVER_ERROR: {"description": "Internal error."},
    },
)
async def session_chat_endpoint(
    session_id: UUID,
    payload: SessionChatRequest,
    principal: Principal = Depends(require_scopes("sessions:write", "inference:execute")),
    db: Session = Depends(get_db),
    model_manager: ModelManager = Depends(get_model_manager),
    lock_manager: SessionLockManager = Depends(get_session_lock_manager),
) -> SessionChatResponse:
    """Execute one persistent, context-aware chat turn in a session."""
    try:
        result = await execute_session_chat_turn(
            db=db,
            model_manager=model_manager,
            lock_manager=lock_manager,
            session_id=session_id,
            user_message=payload.message,
            owner_id=principal.user_id,
        )
    except SessionNotFoundError as exc:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Session not found.",
        ) from exc
    except SessionBusyError as exc:
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail=str(exc),
        ) from exc
    except (
        InvalidSessionStateError,
        InactiveAgentError,
        UnsupportedAgentConfigError,
        ContextOverflowError,
    ) as exc:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
            detail=str(exc),
        ) from exc
    except InferenceCapacityError as exc:
        raise HTTPException(
            status_code=status.HTTP_429_TOO_MANY_REQUESTS,
            detail=str(exc),
        ) from exc
    except ModelUnavailableError as exc:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail=str(exc),
        ) from exc
    except TimeoutError as exc:
        raise HTTPException(
            status_code=status.HTTP_504_GATEWAY_TIMEOUT,
            detail="LLM inference request timed out.",
        ) from exc
    except SessionServiceError as exc:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Database failure during conversation turn.",
        ) from exc
    except Exception as exc:
        logger.exception("Unexpected error during stateful chat turn.")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Unexpected error during stateful chat turn.",
        ) from exc

    return SessionChatResponse(**result)


@router.post(
    "/{session_id}/chat/stream",
    status_code=status.HTTP_200_OK,
    summary="Stream a stateful chat turn over Server-Sent Events (SSE)",
    description=(
        "Incrementally streams Ollama tokens (`start`, `delta`, `done`, `error` events) "
        "with bounded session history and persists the turn atomically only upon "
        "complete generation. Use Fetch API or streaming HTTP client rather than EventSource."
    ),
    responses={
        status.HTTP_200_OK: {
            "content": {"text/event-stream": {}},
            "description": "SSE token stream.",
        },
        status.HTTP_404_NOT_FOUND: {"description": "Session not found."},
        status.HTTP_409_CONFLICT: {"description": "Overlapping turn for same session."},
        status.HTTP_422_UNPROCESSABLE_CONTENT: {
            "description": "Ended session, inactive agent, or context overflow.",
        },
        status.HTTP_429_TOO_MANY_REQUESTS: {"description": "Inference capacity exceeded."},
        status.HTTP_500_INTERNAL_SERVER_ERROR: {"description": "Internal error."},
    },
)
async def session_chat_stream_endpoint(
    session_id: UUID,
    payload: SessionChatRequest,
    request: Request,
    principal: Principal = Depends(require_scopes("sessions:write", "inference:execute")),
    db: Session = Depends(get_db),
    model_manager: ModelManager = Depends(get_model_manager),
    lock_manager: SessionLockManager = Depends(get_session_lock_manager),
) -> StreamingResponse:
    """Stream a persistent chat turn incrementally over SSE."""
    try:
        stream_iterator = await start_session_chat_stream_async(
            db=db,
            model_manager=model_manager,
            lock_manager=lock_manager,
            session_id=session_id,
            user_message=payload.message,
            is_disconnected=request.is_disconnected,
            owner_id=principal.user_id,
        )
    except SessionNotFoundError as exc:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Session not found.",
        ) from exc
    except SessionBusyError as exc:
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail=str(exc),
        ) from exc
    except (
        InvalidSessionStateError,
        InactiveAgentError,
        UnsupportedAgentConfigError,
        ContextOverflowError,
    ) as exc:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
            detail=str(exc),
        ) from exc
    except InferenceCapacityError as exc:
        raise HTTPException(
            status_code=status.HTTP_429_TOO_MANY_REQUESTS,
            detail=str(exc),
        ) from exc
    except SessionServiceError as exc:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Database failure preparing streaming chat.",
        ) from exc
    except Exception as exc:
        logger.exception("Unexpected error starting stateful streaming chat.")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Unexpected error starting stateful chat stream.",
        ) from exc

    return StreamingResponse(
        stream_iterator,
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "X-Accel-Buffering": "no",
        },
    )


@router.post(
    "/{session_id}/voice",
    status_code=status.HTTP_200_OK,
    response_class=Response,
    summary="Execute a stateful voice-to-voice turn within a persistent session",
    description=(
        "Accepts multipart WAV audio (`<= 10 MB`, `<= 30s`), runs Faster Whisper STT -> "
        "bounded session context -> Ollama LLM -> Kokoro TTS, persists the recognized "
        "user transcript and assistant reply, and returns 24 kHz `audio/wav` with "
        "stage latency headers."
    ),
    responses={
        status.HTTP_200_OK: {
            "content": {"audio/wav": {}},
            "description": "Synthesized agent response WAV audio.",
            "headers": {
                "X-Session-Id": {"schema": {"type": "string"}},
                "X-Agent-Id": {"schema": {"type": "string"}},
                "X-STT-Latency-Seconds": {"schema": {"type": "string"}},
                "X-LLM-Latency-Seconds": {"schema": {"type": "string"}},
                "X-LLM-TTFT-Seconds": {"schema": {"type": "string"}},
                "X-TTS-Latency-Seconds": {"schema": {"type": "string"}},
                "X-Total-Latency-Seconds": {"schema": {"type": "string"}},
                "X-Audio-Input-Duration-Seconds": {"schema": {"type": "string"}},
                "X-Audio-Output-Duration-Seconds": {"schema": {"type": "string"}},
                "X-Audio-Sample-Rate": {"schema": {"type": "string"}},
            },
        },
        status.HTTP_404_NOT_FOUND: {"description": "Session not found."},
        status.HTTP_409_CONFLICT: {"description": "Overlapping turn for same session."},
        413: {"description": "Uploaded audio exceeds maximum permitted size."},
        status.HTTP_422_UNPROCESSABLE_CONTENT: {
            "description": (
                "Ended session, inactive agent, invalid/corrupt WAV, duration exceeded, "
                "empty transcription, or context overflow."
            ),
        },
        status.HTTP_429_TOO_MANY_REQUESTS: {"description": "Inference capacity exceeded."},
        status.HTTP_503_SERVICE_UNAVAILABLE: {"description": "AI service unavailable."},
        status.HTTP_504_GATEWAY_TIMEOUT: {"description": "Voice turn timed out."},
        status.HTTP_500_INTERNAL_SERVER_ERROR: {"description": "Internal error."},
    },
)
async def session_voice_endpoint(
    session_id: UUID,
    audio: UploadFile = File(
        ...,
        description="WAV audio file (RIFF/WAVE, up to 10 MB and 30 seconds).",
    ),
    principal: Principal = Depends(require_scopes("sessions:write", "inference:execute")),
    db: Session = Depends(get_db),
    model_manager: ModelManager = Depends(get_model_manager),
    lock_manager: SessionLockManager = Depends(get_session_lock_manager),
) -> Response:
    """Execute Uploaded WAV -> STT -> Session Context -> LLM -> TTS -> WAV."""
    try:
        raw_bytes = await read_validated_upload(
            audio,
            max_bytes=model_manager.settings.MAX_UPLOAD_AUDIO_BYTES,
        )
        wav_bytes, metrics = await execute_session_voice_turn(
            db=db,
            model_manager=model_manager,
            lock_manager=lock_manager,
            session_id=session_id,
            raw_wav_bytes=raw_bytes,
            owner_id=principal.user_id,
        )
    except SessionNotFoundError as exc:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Session not found.",
        ) from exc
    except SessionBusyError as exc:
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail=str(exc),
        ) from exc
    except UploadTooLargeError as exc:
        raise HTTPException(status_code=413, detail=str(exc)) from exc
    except (
        InvalidSessionStateError,
        InactiveAgentError,
        UnsupportedAgentConfigError,
        UnsupportedLanguageError,
        InvalidAudioError,
        AudioDurationExceededError,
        EmptyTranscriptionError,
        ContextOverflowError,
    ) as exc:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
            detail=str(exc),
        ) from exc
    except InferenceCapacityError as exc:
        raise HTTPException(
            status_code=status.HTTP_429_TOO_MANY_REQUESTS,
            detail=str(exc),
        ) from exc
    except (ModelInitializationError, ModelUnavailableError) as exc:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail=str(exc),
        ) from exc
    except TimeoutError as exc:
        raise HTTPException(
            status_code=status.HTTP_504_GATEWAY_TIMEOUT,
            detail="Voice turn timed out.",
        ) from exc
    except SessionServiceError as exc:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Database failure during voice conversation turn.",
        ) from exc
    except Exception as exc:
        logger.exception("Unexpected error during stateful voice turn.")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Unexpected error during stateful voice turn.",
        ) from exc

    headers = {
        "X-Session-Id": str(metrics["session_id"]),
        "X-Agent-Id": str(metrics["agent_id"]),
        "X-STT-Latency-Seconds": f"{metrics['stt_latency_seconds']:.4f}",
        "X-LLM-Latency-Seconds": f"{metrics['llm_latency_seconds']:.4f}",
        "X-LLM-TTFT-Seconds": f"{metrics['llm_ttft_seconds']:.4f}",
        "X-TTS-Latency-Seconds": f"{metrics['tts_latency_seconds']:.4f}",
        "X-Total-Latency-Seconds": f"{metrics['total_latency_seconds']:.4f}",
        "X-Audio-Input-Duration-Seconds": f"{metrics['input_duration_seconds']:.4f}",
        "X-Audio-Output-Duration-Seconds": f"{metrics['output_duration_seconds']:.4f}",
        "X-Audio-Sample-Rate": str(metrics["sample_rate"]),
        **rag_http_headers_from_metrics(metrics),
        **tool_http_headers_from_metrics(metrics),
    }
    return Response(content=wav_bytes, media_type="audio/wav", headers=headers)
