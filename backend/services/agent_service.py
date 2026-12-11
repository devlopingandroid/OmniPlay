"""Service layer for managing configurable Voice AI agents."""

import logging
from uuid import UUID

from sqlalchemy import func, select
from sqlalchemy.exc import SQLAlchemyError
from sqlalchemy.orm import Session

from backend.core.config import Settings, get_settings
from backend.models.agent import Agent
from backend.models.base import utc_now
from backend.schemas.agent import AgentCreate, AgentUpdate

logger = logging.getLogger("voice_ai_platform.agent_service")


class AgentNotFoundError(Exception):
    """Raised when the requested agent UUID does not exist."""


class AgentServiceError(Exception):
    """Raised when a sanitized database transaction error occurs."""


def _escape_like(term: str) -> str:
    """Escape SQL LIKE wildcards for safe substring filtering."""
    return term.replace("\\", "\\\\").replace("%", "\\%").replace("_", "\\_")


def create_agent(
    db: Session,
    payload: AgentCreate,
    settings: Settings | None = None,
) -> Agent:
    """Persist a new Voice AI agent using centralized defaults for omitted fields."""
    active_settings = settings or get_settings()
    provided = payload.model_fields_set

    agent = Agent(
        name=payload.name,
        description=payload.description,
        system_prompt=payload.system_prompt,
        llm_model=(
            payload.llm_model
            if "llm_model" in provided
            else active_settings.LLM_MODEL
        ),
        stt_model=(
            payload.stt_model
            if "stt_model" in provided
            else active_settings.STT_MODEL
        ),
        tts_model=(
            payload.tts_model
            if "tts_model" in provided
            else active_settings.TTS_MODEL
        ),
        voice=(
            payload.voice
            if "voice" in provided
            else active_settings.TTS_VOICE
        ),
        language=payload.language,
        temperature=payload.temperature,
        max_tokens=payload.max_tokens,
        is_active=payload.is_active,
    )

    try:
        db.add(agent)
        db.commit()
        db.refresh(agent)
    except SQLAlchemyError as exc:
        db.rollback()
        logger.error("Failed to create agent due to database error.")
        raise AgentServiceError("Unable to persist agent configuration.") from exc

    logger.info("Created agent id=%s", agent.id)
    return agent


def list_agents(
    db: Session,
    *,
    limit: int = 20,
    offset: int = 0,
    search: str | None = None,
    is_active: bool | None = None,
    include_inactive: bool = False,
) -> tuple[list[Agent], int]:
    """Query paginated agents and total count using SQL filtering."""
    filters = []

    if is_active is not None:
        filters.append(Agent.is_active.is_(is_active))
    elif not include_inactive:
        filters.append(Agent.is_active.is_(True))

    if search is not None:
        cleaned_search = search.strip()
        if cleaned_search:
            escaped = _escape_like(cleaned_search)
            filters.append(Agent.name.ilike(f"%{escaped}%", escape="\\"))

    try:
        count_stmt = select(func.count(Agent.id)).where(*filters)
        total = int(db.execute(count_stmt).scalar_one())

        list_stmt = (
            select(Agent)
            .where(*filters)
            .order_by(Agent.created_at.desc(), Agent.id.asc())
            .limit(limit)
            .offset(offset)
        )
        items = list(db.execute(list_stmt).scalars().all())
    except SQLAlchemyError as exc:
        logger.error("Failed to list agents due to database error.")
        raise AgentServiceError("Unable to retrieve agents.") from exc

    return items, total


def get_agent_by_id(db: Session, agent_id: UUID) -> Agent:
    """Retrieve a single agent by UUID (active or inactive) or raise not found."""
    try:
        agent = db.get(Agent, agent_id)
    except SQLAlchemyError as exc:
        logger.error("Failed to retrieve agent id=%s.", agent_id)
        raise AgentServiceError("Unable to retrieve agent.") from exc

    if agent is None:
        raise AgentNotFoundError(f"Agent {agent_id} not found.")

    return agent


def update_agent(
    db: Session,
    agent_id: UUID,
    payload: AgentUpdate,
) -> Agent:
    """Partially update explicitly supplied fields on an existing agent."""
    agent = get_agent_by_id(db, agent_id)
    updates = payload.model_dump(exclude_unset=True)

    if not updates:
        return agent

    for field_name, value in updates.items():
        setattr(agent, field_name, value)
    agent.updated_at = utc_now()

    try:
        db.commit()
        db.refresh(agent)
    except SQLAlchemyError as exc:
        db.rollback()
        logger.error("Failed to update agent id=%s.", agent_id)
        raise AgentServiceError("Unable to update agent configuration.") from exc

    logger.info("Updated agent id=%s fields=%s", agent.id, sorted(updates.keys()))
    return agent


def deactivate_agent(db: Session, agent_id: UUID) -> None:
    """Soft-delete an agent by setting is_active=False idempotently."""
    agent = get_agent_by_id(db, agent_id)

    if not agent.is_active:
        logger.info("Agent id=%s is already inactive.", agent_id)
        return

    agent.is_active = False
    agent.updated_at = utc_now()

    try:
        db.commit()
    except SQLAlchemyError as exc:
        db.rollback()
        logger.error("Failed to deactivate agent id=%s.", agent_id)
        raise AgentServiceError("Unable to deactivate agent.") from exc

    logger.info("Deactivated agent id=%s", agent_id)
