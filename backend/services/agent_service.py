"""Service layer for managing configurable Voice AI agents."""

import logging
from uuid import UUID

from sqlalchemy import func, select
from sqlalchemy.exc import SQLAlchemyError
from sqlalchemy.orm import Session

from backend.core.config import Settings, get_settings
from backend.core.profiles import (
    MODEL_PROFILES,
    base_language_code,
    infer_model_profile,
    resolve_profile_spec,
    validate_stt_language_compatibility,
)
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
    *,
    owner_id: UUID | None = None,
) -> Agent:
    """Persist a new Voice AI agent using profile presets and centralized defaults."""
    active_settings = settings or get_settings()
    provided = payload.model_fields_set

    requested_profile = (
        payload.model_profile
        if "model_profile" in provided and payload.model_profile is not None
        else active_settings.MODEL_PROFILE
    )
    profile_spec = (
        resolve_profile_spec(requested_profile)
        if requested_profile in MODEL_PROFILES
        else None
    )

    llm_model = (
        payload.llm_model
        if "llm_model" in provided
        else (profile_spec.llm_model if profile_spec else active_settings.LLM_MODEL)
    )
    if "stt_model" in provided:
        stt_model = payload.stt_model
    elif "model_profile" in provided and profile_spec is not None:
        stt_model = profile_spec.stt_model
    elif base_language_code(payload.language) != "en":
        stt_model = "small"
    else:
        stt_model = active_settings.STT_MODEL

    stt_beam_size = (
        payload.stt_beam_size
        if "stt_beam_size" in provided
        else (profile_spec.stt_beam_size if profile_spec else active_settings.STT_BEAM_SIZE)
    )
    tts_model = (
        payload.tts_model
        if "tts_model" in provided
        else (profile_spec.tts_model if profile_spec else active_settings.TTS_MODEL)
    )
    tts_runtime = (
        payload.tts_runtime
        if "tts_runtime" in provided
        else (profile_spec.tts_runtime if profile_spec else active_settings.TTS_RUNTIME)
    )

    validate_stt_language_compatibility(stt_model, payload.language)
    resolved_profile = infer_model_profile(
        stt_model=stt_model,
        stt_beam_size=stt_beam_size,
        llm_model=llm_model,
        tts_model=tts_model,
        tts_runtime=tts_runtime,
    )

    agent = Agent(
        owner_id=owner_id,
        name=payload.name,
        description=payload.description,
        system_prompt=payload.system_prompt,
        model_profile=resolved_profile,
        llm_model=llm_model,
        stt_model=stt_model,
        stt_beam_size=stt_beam_size,
        tts_model=tts_model,
        tts_runtime=tts_runtime,
        voice=(
            payload.voice
            if "voice" in provided
            else active_settings.TTS_VOICE
        ),
        language=payload.language,
        vocabulary_hints=payload.vocabulary_hints,
        temperature=payload.temperature,
        max_tokens=payload.max_tokens,
        rag_enabled=(
            payload.rag_enabled
            if "rag_enabled" in provided
            else active_settings.RAG_DEFAULT_ENABLED
        ),
        retrieval_top_k=(
            payload.retrieval_top_k
            if "retrieval_top_k" in provided
            else active_settings.RETRIEVAL_TOP_K_DEFAULT
        ),
        retrieval_min_similarity=(
            payload.retrieval_min_similarity
            if "retrieval_min_similarity" in provided
            else active_settings.RETRIEVAL_SIMILARITY_THRESHOLD
        ),
        rag_context_token_budget=(
            payload.rag_context_token_budget
            if "rag_context_token_budget" in provided
            else active_settings.RETRIEVAL_CONTEXT_TOKEN_BUDGET
        ),
        knowledge_response_policy=(
            payload.knowledge_response_policy
            if "knowledge_response_policy" in provided
            else active_settings.RAG_DEFAULT_POLICY
        ),
        tools_enabled=(
            payload.tools_enabled
            if "tools_enabled" in provided
            else active_settings.TOOLS_DEFAULT_ENABLED
        ),
        max_tool_calls_per_turn=(
            payload.max_tool_calls_per_turn
            if "max_tool_calls_per_turn" in provided
            else active_settings.TOOLS_MAX_CALLS_PER_TURN
        ),
        tool_execution_policy=(
            payload.tool_execution_policy
            if "tool_execution_policy" in provided
            else "confirm_side_effects"
        ),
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
    owner_id: UUID | None = None,
    limit: int = 20,
    offset: int = 0,
    search: str | None = None,
    is_active: bool | None = None,
    include_inactive: bool = False,
) -> tuple[list[Agent], int]:
    """Query paginated agents and total count using SQL filtering."""
    filters = []

    if owner_id is not None:
        filters.append(Agent.owner_id == owner_id)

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


def get_agent_by_id(
    db: Session,
    agent_id: UUID,
    *,
    owner_id: UUID | None = None,
) -> Agent:
    """Retrieve a single agent by UUID (active or inactive) or raise not found."""
    try:
        if owner_id is not None:
            agent = db.scalar(
                select(Agent).where(Agent.id == agent_id, Agent.owner_id == owner_id)
            )
        else:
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
    *,
    owner_id: UUID | None = None,
) -> Agent:
    """Partially update explicitly supplied fields and validate profile/language compatibility."""
    agent = get_agent_by_id(db, agent_id, owner_id=owner_id)
    updates = payload.model_dump(exclude_unset=True)

    if not updates:
        return agent

    requested_profile = updates.pop("model_profile", None)
    if requested_profile in MODEL_PROFILES:
        spec = resolve_profile_spec(requested_profile)
        updates.setdefault("llm_model", spec.llm_model)
        updates.setdefault("stt_model", spec.stt_model)
        updates.setdefault("stt_beam_size", spec.stt_beam_size)
        updates.setdefault("tts_model", spec.tts_model)
        updates.setdefault("tts_runtime", spec.tts_runtime)

    final_llm = updates.get("llm_model", agent.llm_model)
    final_stt = updates.get("stt_model", agent.stt_model)
    final_beam = updates.get("stt_beam_size", agent.stt_beam_size)
    final_tts = updates.get("tts_model", agent.tts_model)
    final_runtime = updates.get("tts_runtime", agent.tts_runtime)
    final_language = updates.get("language", agent.language)

    validate_stt_language_compatibility(final_stt, final_language)
    updates["model_profile"] = infer_model_profile(
        stt_model=final_stt,
        stt_beam_size=final_beam,
        llm_model=final_llm,
        tts_model=final_tts,
        tts_runtime=final_runtime,
    )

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


def deactivate_agent(
    db: Session,
    agent_id: UUID,
    *,
    owner_id: UUID | None = None,
) -> None:
    """Soft-delete an agent by setting is_active=False idempotently."""
    agent = get_agent_by_id(db, agent_id, owner_id=owner_id)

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
