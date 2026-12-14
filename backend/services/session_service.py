"""Service layer for persistent conversation sessions and per-session locking."""

from __future__ import annotations

import logging
import threading
from uuid import UUID

from fastapi import Request
from sqlalchemy import func, select
from sqlalchemy.exc import SQLAlchemyError
from sqlalchemy.orm import Session

from backend.core.config import Settings, get_settings
from backend.core.profiles import (
    SUPPORTED_TTS_RUNTIMES,
    validate_stt_language_compatibility,
)
from backend.models.agent import Agent
from backend.models.base import utc_now
from backend.models.message import Message
from backend.models.session import ConversationSession, SESSION_STATUSES
from backend.schemas.agent import (
    SUPPORTED_KOKORO_VOICES,
    SUPPORTED_LLM_MODELS,
    SUPPORTED_STT_MODELS,
    SUPPORTED_TTS_MODELS,
)
from backend.services.agent_service import get_agent_by_id
from backend.services.llm_service import InactiveAgentError, UnsupportedAgentConfigError

logger = logging.getLogger("voice_ai_platform.session_service")


class SessionNotFoundError(Exception):
    """Raised when the requested conversation session UUID does not exist."""


class InvalidSessionStateError(ValueError):
    """Raised when an operation is invalid for the session's current status."""


class SessionBusyError(RuntimeError):
    """Raised when another turn or lifecycle transition is in flight for the session."""


class SessionServiceError(Exception):
    """Raised when a sanitized database error occurs in session management."""


class SessionLockManager:
    """In-process per-session concurrency guard with bounded O(in-flight) memory.

    Note:
        This lock manager synchronizes requests within a single backend worker
        process and does not provide multi-process or distributed coordination.
    """

    def __init__(self) -> None:
        self._registry_lock = threading.Lock()
        self._in_flight: set[UUID] = set()

    def acquire(self, session_id: UUID) -> bool:
        """Attempt to claim exclusive turn execution for `session_id`."""
        with self._registry_lock:
            if session_id in self._in_flight:
                return False
            self._in_flight.add(session_id)
            return True

    def release(self, session_id: UUID) -> None:
        """Release exclusive execution claim for `session_id`."""
        with self._registry_lock:
            self._in_flight.discard(session_id)

    @property
    def active_lock_count(self) -> int:
        """Return number of sessions currently executing a turn (for diagnostics/tests)."""
        with self._registry_lock:
            return len(self._in_flight)


def get_session_lock_manager(request: Request) -> SessionLockManager:
    """FastAPI dependency returning the application-scoped SessionLockManager."""
    return request.app.state.session_lock_manager


def _validate_agent_for_new_session(agent, settings: Settings) -> None:
    if not agent.is_active:
        raise InactiveAgentError("Cannot create session for an inactive agent.")

    if agent.llm_model not in (SUPPORTED_LLM_MODELS | {settings.LLM_MODEL}):
        raise UnsupportedAgentConfigError(
            f"Unsupported llm_model '{agent.llm_model}' on agent."
        )
    if agent.stt_model not in (SUPPORTED_STT_MODELS | {settings.STT_MODEL}):
        raise UnsupportedAgentConfigError(
            f"Unsupported stt_model '{agent.stt_model}' on agent."
        )
    if agent.tts_model not in (SUPPORTED_TTS_MODELS | {settings.TTS_MODEL}):
        raise UnsupportedAgentConfigError(
            f"Unsupported tts_model '{agent.tts_model}' on agent."
        )
    tts_runtime = getattr(agent, "tts_runtime", settings.TTS_RUNTIME)
    if tts_runtime not in SUPPORTED_TTS_RUNTIMES:
        raise UnsupportedAgentConfigError(
            f"Unsupported tts_runtime '{tts_runtime}' on agent."
        )
    if agent.voice not in (SUPPORTED_KOKORO_VOICES | {settings.TTS_VOICE}):
        raise UnsupportedAgentConfigError(
            f"Unsupported voice '{agent.voice}' on agent."
        )
    try:
        validate_stt_language_compatibility(agent.stt_model, agent.language)
    except ValueError as exc:
        raise UnsupportedAgentConfigError(str(exc)) from exc


def create_session(
    db: Session,
    agent_id: UUID,
    settings: Settings | None = None,
    *,
    owner_id: UUID | None = None,
) -> ConversationSession:
    """Create a new active conversation session with an immutable agent snapshot."""
    active_settings = settings or get_settings()
    agent = get_agent_by_id(db, agent_id, owner_id=owner_id)
    _validate_agent_for_new_session(agent, active_settings)

    session_obj = ConversationSession(
        agent_id=agent.id,
        status="active",
        snapshot_system_prompt=agent.system_prompt,
        snapshot_model_profile=getattr(agent, "model_profile", active_settings.MODEL_PROFILE),
        snapshot_llm_model=agent.llm_model,
        snapshot_stt_model=agent.stt_model,
        snapshot_stt_beam_size=getattr(agent, "stt_beam_size", active_settings.STT_BEAM_SIZE),
        snapshot_tts_model=agent.tts_model,
        snapshot_tts_runtime=getattr(agent, "tts_runtime", active_settings.TTS_RUNTIME),
        snapshot_voice=agent.voice,
        snapshot_language=agent.language,
        snapshot_vocabulary_hints=getattr(agent, "vocabulary_hints", None),
        snapshot_temperature=agent.temperature,
        snapshot_max_tokens=agent.max_tokens,
        snapshot_rag_enabled=getattr(agent, "rag_enabled", active_settings.RAG_DEFAULT_ENABLED),
        snapshot_retrieval_top_k=getattr(
            agent, "retrieval_top_k", active_settings.RETRIEVAL_TOP_K_DEFAULT
        ),
        snapshot_retrieval_min_similarity=getattr(
            agent, "retrieval_min_similarity", active_settings.RETRIEVAL_SIMILARITY_THRESHOLD
        ),
        snapshot_rag_context_token_budget=getattr(
            agent, "rag_context_token_budget", active_settings.RETRIEVAL_CONTEXT_TOKEN_BUDGET
        ),
        snapshot_knowledge_response_policy=getattr(
            agent, "knowledge_response_policy", active_settings.RAG_DEFAULT_POLICY
        ),
        snapshot_tools_enabled=getattr(
            agent, "tools_enabled", active_settings.TOOLS_DEFAULT_ENABLED
        ),
        snapshot_max_tool_calls_per_turn=getattr(
            agent, "max_tool_calls_per_turn", active_settings.TOOLS_MAX_CALLS_PER_TURN
        ),
        snapshot_tool_execution_policy=getattr(
            agent, "tool_execution_policy", "confirm_side_effects"
        ),
    )

    try:
        db.add(session_obj)
        db.commit()
        db.refresh(session_obj)
    except SQLAlchemyError as exc:
        db.rollback()
        logger.error("Database failure creating session for agent=%s.", agent_id)
        raise SessionServiceError("Unable to create conversation session.") from exc

    logger.info("Created session id=%s agent_id=%s", session_obj.id, agent_id)
    return session_obj


def list_sessions(
    db: Session,
    *,
    owner_id: UUID | None = None,
    limit: int = 20,
    offset: int = 0,
    agent_id: UUID | None = None,
    status: str | None = None,
) -> tuple[list[ConversationSession], int]:
    """List paginated conversation sessions with optional agent and status filters."""
    if status is not None and status not in SESSION_STATUSES:
        raise InvalidSessionStateError(
            f"Unsupported session status filter '{status}'."
        )

    filters = []
    if owner_id is not None:
        filters.append(Agent.owner_id == owner_id)
    if agent_id is not None:
        filters.append(ConversationSession.agent_id == agent_id)
    if status is not None:
        filters.append(ConversationSession.status == status)

    try:
        count_stmt = (
            select(func.count(ConversationSession.id))
            .join(Agent, ConversationSession.agent_id == Agent.id)
            .where(*filters)
        )
        total = int(db.execute(count_stmt).scalar_one())

        list_stmt = (
            select(ConversationSession)
            .join(Agent, ConversationSession.agent_id == Agent.id)
            .where(*filters)
            .order_by(
                ConversationSession.started_at.desc(),
                ConversationSession.id.asc(),
            )
            .limit(limit)
            .offset(offset)
        )
        items = list(db.execute(list_stmt).scalars().all())
    except SQLAlchemyError as exc:
        logger.error("Database failure listing sessions.")
        raise SessionServiceError("Unable to retrieve conversation sessions.") from exc

    return items, total


def get_session_by_id(
    db: Session,
    session_id: UUID,
    *,
    owner_id: UUID | None = None,
) -> ConversationSession:
    """Retrieve a conversation session by UUID or raise SessionNotFoundError."""
    try:
        if owner_id is not None:
            session_obj = db.scalar(
                select(ConversationSession)
                .join(Agent, ConversationSession.agent_id == Agent.id)
                .where(
                    ConversationSession.id == session_id,
                    Agent.owner_id == owner_id,
                )
            )
        else:
            session_obj = db.get(ConversationSession, session_id)
    except SQLAlchemyError as exc:
        logger.error("Database failure retrieving session id=%s.", session_id)
        raise SessionServiceError("Unable to retrieve conversation session.") from exc

    if session_obj is None:
        raise SessionNotFoundError(f"Session {session_id} not found.")

    return session_obj


def list_session_messages(
    db: Session,
    session_id: UUID,
    *,
    owner_id: UUID | None = None,
    limit: int = 50,
    offset: int = 0,
) -> tuple[list[Message], int]:
    """Return paginated chronological messages for an existing session."""
    get_session_by_id(db, session_id, owner_id=owner_id)

    try:
        count_stmt = select(func.count(Message.id)).where(
            Message.session_id == session_id
        )
        total = int(db.execute(count_stmt).scalar_one())

        list_stmt = (
            select(Message)
            .where(Message.session_id == session_id)
            .order_by(
                Message.sequence_number.asc(),
                Message.created_at.asc(),
                Message.id.asc(),
            )
            .limit(limit)
            .offset(offset)
        )
        items = list(db.execute(list_stmt).scalars().all())
    except SQLAlchemyError as exc:
        logger.error("Database failure listing messages for session id=%s.", session_id)
        raise SessionServiceError("Unable to retrieve session messages.") from exc

    return items, total


def end_session(
    db: Session,
    session_id: UUID,
    *,
    owner_id: UUID | None = None,
    target_status: str = "completed",
    lock_manager: SessionLockManager | None = None,
) -> ConversationSession:
    """Transition an active session to `completed` or `cancelled` safely."""
    if target_status not in ("completed", "cancelled"):
        raise InvalidSessionStateError(
            f"Unsupported terminal session status '{target_status}'."
        )

    acquired = True
    if lock_manager is not None:
        acquired = lock_manager.acquire(session_id)
    if not acquired:
        raise SessionBusyError(
            "Session has an active conversation turn in progress."
        )

    try:
        session_obj = get_session_by_id(db, session_id, owner_id=owner_id)

        # Idempotent if already in the requested terminal status
        if session_obj.status == target_status:
            return session_obj

        if session_obj.status != "active":
            raise InvalidSessionStateError(
                f"Cannot transition session from '{session_obj.status}' to '{target_status}'."
            )

        session_obj.status = target_status
        session_obj.ended_at = utc_now()

        try:
            db.commit()
            db.refresh(session_obj)
        except SQLAlchemyError as exc:
            db.rollback()
            logger.error("Database failure ending session id=%s.", session_id)
            raise SessionServiceError("Unable to end conversation session.") from exc

        logger.info("Ended session id=%s status=%s", session_id, target_status)
        return session_obj
    finally:
        if lock_manager is not None:
            lock_manager.release(session_id)
