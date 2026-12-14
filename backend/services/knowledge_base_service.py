"""Service layer for Knowledge Base CRUD and Agent-KB associations."""

from __future__ import annotations

import logging
from uuid import UUID

from sqlalchemy import func, select
from sqlalchemy.exc import IntegrityError, SQLAlchemyError
from sqlalchemy.orm import Session

from backend.models.agent_knowledge_base import AgentKnowledgeBase
from backend.models.base import utc_now
from backend.models.knowledge_base import KnowledgeBase
from backend.schemas.knowledge_base import KnowledgeBaseCreate, KnowledgeBaseUpdate
from backend.services.agent_service import get_agent_by_id
from backend.services.knowledge_cache import get_shared_knowledge_cache

logger = logging.getLogger("voice_ai_platform.knowledge_base_service")


class KnowledgeBaseError(Exception):
    """Base error for knowledge base management."""


class KnowledgeBaseNotFoundError(KnowledgeBaseError):
    """Raised when a knowledge base or link does not exist for the owner."""


class KnowledgeBaseInactiveError(ValueError):
    """Raised when attaching or modifying an inactive knowledge base or agent."""


class KnowledgeBaseConflictError(ValueError):
    """Raised on duplicate agent-knowledge-base associations."""


def _escape_like(term: str) -> str:
    return term.replace("\\", "\\\\").replace("%", "\\%").replace("_", "\\_")


def create_knowledge_base(
    db: Session,
    *,
    owner_id: UUID,
    payload: KnowledgeBaseCreate,
) -> KnowledgeBase:
    """Create and persist an owner-scoped knowledge base."""
    kb = KnowledgeBase(
        owner_id=owner_id,
        name=payload.name,
        description=payload.description,
        is_active=True,
    )
    try:
        db.add(kb)
        db.commit()
        db.refresh(kb)
    except SQLAlchemyError as exc:
        db.rollback()
        logger.error("Database failure creating knowledge base for owner=%s.", owner_id)
        raise KnowledgeBaseError("Unable to create knowledge base.") from exc

    logger.info("Created knowledge_base id=%s owner=%s", kb.id, owner_id)
    return kb


def list_knowledge_bases(
    db: Session,
    *,
    owner_id: UUID,
    limit: int = 20,
    offset: int = 0,
    search: str | None = None,
    is_active: bool | None = None,
    include_inactive: bool = False,
) -> tuple[list[KnowledgeBase], int]:
    """Return deterministically ordered knowledge bases owned by `owner_id`."""
    filters = [KnowledgeBase.owner_id == owner_id]
    if is_active is not None:
        filters.append(KnowledgeBase.is_active.is_(is_active))
    elif not include_inactive:
        filters.append(KnowledgeBase.is_active.is_(True))

    if search is not None:
        cleaned = search.strip()
        if cleaned:
            escaped = _escape_like(cleaned)
            filters.append(KnowledgeBase.name.ilike(f"%{escaped}%", escape="\\"))

    try:
        total = int(
            db.execute(select(func.count(KnowledgeBase.id)).where(*filters)).scalar_one()
        )
        stmt = (
            select(KnowledgeBase)
            .where(*filters)
            .order_by(KnowledgeBase.created_at.desc(), KnowledgeBase.id.asc())
            .limit(limit)
            .offset(offset)
        )
        items = list(db.execute(stmt).scalars().all())
    except SQLAlchemyError as exc:
        logger.error("Database failure listing knowledge bases.")
        raise KnowledgeBaseError("Unable to retrieve knowledge bases.") from exc

    return items, total


def get_knowledge_base(
    db: Session,
    kb_id: UUID,
    *,
    owner_id: UUID,
) -> KnowledgeBase:
    """Fetch a knowledge base strictly scoped to `owner_id`."""
    try:
        kb = db.scalar(
            select(KnowledgeBase).where(
                KnowledgeBase.id == kb_id,
                KnowledgeBase.owner_id == owner_id,
            )
        )
    except SQLAlchemyError as exc:
        logger.error("Database failure fetching knowledge_base=%s.", kb_id)
        raise KnowledgeBaseError("Unable to retrieve knowledge base.") from exc

    if kb is None:
        raise KnowledgeBaseNotFoundError(f"Knowledge base {kb_id} not found.")
    return kb


def update_knowledge_base(
    db: Session,
    kb_id: UUID,
    payload: KnowledgeBaseUpdate,
    *,
    owner_id: UUID,
) -> KnowledgeBase:
    """Partially update an owner-scoped knowledge base."""
    kb = get_knowledge_base(db, kb_id, owner_id=owner_id)
    updates = payload.model_dump(exclude_unset=True)
    if not updates:
        return kb

    for field_name, value in updates.items():
        setattr(kb, field_name, value)
    kb.updated_at = utc_now()

    try:
        db.commit()
        db.refresh(kb)
    except SQLAlchemyError as exc:
        db.rollback()
        logger.error("Database failure updating knowledge_base=%s.", kb_id)
        raise KnowledgeBaseError("Unable to update knowledge base.") from exc

    logger.info("Updated knowledge_base id=%s fields=%s", kb.id, sorted(updates.keys()))
    get_shared_knowledge_cache().invalidate_knowledge_base(kb.id)
    return kb


def deactivate_knowledge_base(
    db: Session,
    kb_id: UUID,
    *,
    owner_id: UUID,
) -> None:
    """Reversibly deactivate a knowledge base (`is_active = False`) preserving records."""
    kb = get_knowledge_base(db, kb_id, owner_id=owner_id)
    if not kb.is_active:
        return

    kb.is_active = False
    kb.updated_at = utc_now()
    try:
        db.commit()
    except SQLAlchemyError as exc:
        db.rollback()
        logger.error("Database failure deactivating knowledge_base=%s.", kb_id)
        raise KnowledgeBaseError("Unable to deactivate knowledge base.") from exc

    logger.info("Deactivated knowledge_base id=%s", kb_id)
    get_shared_knowledge_cache().invalidate_knowledge_base(kb_id)


def attach_knowledge_base_to_agent(
    db: Session,
    *,
    agent_id: UUID,
    kb_id: UUID,
    owner_id: UUID,
) -> AgentKnowledgeBase:
    """Associate an active knowledge base with an active same-owner agent."""
    agent = get_agent_by_id(db, agent_id, owner_id=owner_id)
    if not agent.is_active:
        raise KnowledgeBaseInactiveError("Cannot attach knowledge bases to an inactive agent.")

    kb = get_knowledge_base(db, kb_id, owner_id=owner_id)
    if not kb.is_active:
        raise KnowledgeBaseInactiveError("Cannot attach an inactive knowledge base to an agent.")

    existing = db.scalar(
        select(AgentKnowledgeBase).where(
            AgentKnowledgeBase.agent_id == agent.id,
            AgentKnowledgeBase.knowledge_base_id == kb.id,
        )
    )
    if existing is not None:
        raise KnowledgeBaseConflictError(
            "Knowledge base is already associated with this agent."
        )

    link = AgentKnowledgeBase(agent_id=agent.id, knowledge_base_id=kb.id)
    try:
        db.add(link)
        db.commit()
        db.refresh(link)
    except IntegrityError as exc:
        db.rollback()
        raise KnowledgeBaseConflictError(
            "Knowledge base is already associated with this agent."
        ) from exc
    except SQLAlchemyError as exc:
        db.rollback()
        raise KnowledgeBaseError("Unable to attach knowledge base to agent.") from exc

    get_shared_knowledge_cache().invalidate_knowledge_base(kb.id)
    return link


def list_agent_knowledge_bases(
    db: Session,
    *,
    agent_id: UUID,
    owner_id: UUID,
) -> list[KnowledgeBase]:
    """List knowledge bases attached to an owner's agent deterministically."""
    agent = get_agent_by_id(db, agent_id, owner_id=owner_id)
    try:
        stmt = (
            select(KnowledgeBase)
            .join(
                AgentKnowledgeBase,
                AgentKnowledgeBase.knowledge_base_id == KnowledgeBase.id,
            )
            .where(
                AgentKnowledgeBase.agent_id == agent.id,
                KnowledgeBase.owner_id == owner_id,
            )
            .order_by(AgentKnowledgeBase.created_at.asc(), KnowledgeBase.id.asc())
        )
        return list(db.execute(stmt).scalars().all())
    except SQLAlchemyError as exc:
        raise KnowledgeBaseError("Unable to list agent knowledge bases.") from exc


def detach_knowledge_base_from_agent(
    db: Session,
    *,
    agent_id: UUID,
    kb_id: UUID,
    owner_id: UUID,
) -> None:
    """Remove association between an owner's agent and knowledge base."""
    agent = get_agent_by_id(db, agent_id, owner_id=owner_id)
    kb = get_knowledge_base(db, kb_id, owner_id=owner_id)

    link = db.scalar(
        select(AgentKnowledgeBase).where(
            AgentKnowledgeBase.agent_id == agent.id,
            AgentKnowledgeBase.knowledge_base_id == kb.id,
        )
    )
    if link is None:
        raise KnowledgeBaseNotFoundError(
            "Knowledge base is not associated with this agent."
        )

    try:
        db.delete(link)
        db.commit()
    except SQLAlchemyError as exc:
        db.rollback()
        raise KnowledgeBaseError("Unable to detach knowledge base from agent.") from exc

    get_shared_knowledge_cache().invalidate_knowledge_base(kb.id)
