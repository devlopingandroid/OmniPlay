"""ORM model for configurable Voice AI agents."""

from __future__ import annotations

import uuid
from datetime import datetime
from typing import TYPE_CHECKING

from sqlalchemy import Boolean, CheckConstraint, DateTime, Float, ForeignKey, Integer, String, Text, Uuid
from sqlalchemy.orm import Mapped, mapped_column, relationship

from backend.core.config import get_settings
from backend.models.base import Base, utc_now

if TYPE_CHECKING:
    from backend.models.agent_knowledge_base import AgentKnowledgeBase
    from backend.models.agent_tool import AgentTool
    from backend.models.session import ConversationSession
    from backend.models.user import User


def _default_llm_model() -> str:
    return get_settings().LLM_MODEL


def _default_stt_model() -> str:
    return get_settings().STT_MODEL


def _default_stt_beam_size() -> int:
    return get_settings().STT_BEAM_SIZE


def _default_tts_model() -> str:
    return get_settings().TTS_MODEL


def _default_tts_runtime() -> str:
    return get_settings().TTS_RUNTIME


def _default_tts_voice() -> str:
    return get_settings().TTS_VOICE


def _default_model_profile() -> str:
    return get_settings().MODEL_PROFILE


def _default_rag_enabled() -> bool:
    return get_settings().RAG_DEFAULT_ENABLED


def _default_retrieval_top_k() -> int:
    return get_settings().RETRIEVAL_TOP_K_DEFAULT


def _default_retrieval_min_similarity() -> float:
    return get_settings().RETRIEVAL_SIMILARITY_THRESHOLD


def _default_rag_context_token_budget() -> int:
    return get_settings().RETRIEVAL_CONTEXT_TOKEN_BUDGET


def _default_knowledge_response_policy() -> str:
    return get_settings().RAG_DEFAULT_POLICY


class Agent(Base):
    """Configurable AI voice agent stored in the relational database.

    Deletion policy:
        `sessions` references `agents.id` with `ON DELETE RESTRICT` and
        `passive_deletes=True` so historical conversation sessions cannot be
        orphaned or silently deleted when removing an agent. API deletion
        performs soft deactivation (`is_active = False`); reactivate via
        `PATCH /api/v1/agents/{agent_id}` with `{"is_active": true}`.
    """

    __tablename__ = "agents"
    __table_args__ = (
        CheckConstraint(
            "temperature >= 0.0 AND temperature <= 2.0",
            name="temperature_range",
        ),
        CheckConstraint(
            "max_tokens >= 1 AND max_tokens <= 4096",
            name="max_tokens_range",
        ),
        CheckConstraint(
            "stt_beam_size >= 1 AND stt_beam_size <= 5",
            name="stt_beam_size_range",
        ),
        CheckConstraint(
            "retrieval_top_k >= 1 AND retrieval_top_k <= 10",
            name="retrieval_top_k_range",
        ),
        CheckConstraint(
            "retrieval_min_similarity >= 0.0 AND retrieval_min_similarity <= 1.0",
            name="retrieval_min_similarity_range",
        ),
        CheckConstraint(
            "rag_context_token_budget >= 100 AND rag_context_token_budget <= 1500",
            name="rag_context_token_budget_range",
        ),
        CheckConstraint(
            "knowledge_response_policy IN ('knowledge_only', 'hybrid')",
            name="knowledge_response_policy_valid",
        ),
        CheckConstraint(
            "max_tool_calls_per_turn >= 1 AND max_tool_calls_per_turn <= 5",
            name="max_tool_calls_per_turn_range",
        ),
        CheckConstraint(
            "tool_execution_policy IN ('confirm_side_effects', 'confirm_all', 'read_only_only')",
            name="tool_execution_policy_valid",
        ),
        CheckConstraint(
            "length(trim(name)) > 0",
            name="name_not_empty",
        ),
        CheckConstraint(
            "length(trim(system_prompt)) > 0",
            name="system_prompt_not_empty",
        ),
    )

    id: Mapped[uuid.UUID] = mapped_column(
        Uuid(as_uuid=True),
        primary_key=True,
        default=uuid.uuid4,
    )
    owner_id: Mapped[uuid.UUID | None] = mapped_column(
        Uuid(as_uuid=True),
        ForeignKey("users.id", ondelete="RESTRICT"),
        nullable=True,
        index=True,
    )
    name: Mapped[str] = mapped_column(String(100), nullable=False, index=True)
    description: Mapped[str | None] = mapped_column(Text, nullable=True)
    system_prompt: Mapped[str] = mapped_column(Text, nullable=False)
    llm_model: Mapped[str] = mapped_column(
        String(100),
        nullable=False,
        default=_default_llm_model,
    )
    stt_model: Mapped[str] = mapped_column(
        String(100),
        nullable=False,
        default=_default_stt_model,
    )
    stt_beam_size: Mapped[int] = mapped_column(
        Integer,
        nullable=False,
        default=_default_stt_beam_size,
    )
    tts_model: Mapped[str] = mapped_column(
        String(150),
        nullable=False,
        default=_default_tts_model,
    )
    tts_runtime: Mapped[str] = mapped_column(
        String(20),
        nullable=False,
        default=_default_tts_runtime,
    )
    model_profile: Mapped[str] = mapped_column(
        String(32),
        nullable=False,
        default=_default_model_profile,
    )
    voice: Mapped[str] = mapped_column(
        String(100),
        nullable=False,
        default=_default_tts_voice,
    )
    vocabulary_hints: Mapped[str | None] = mapped_column(
        Text,
        nullable=True,
        default=None,
    )
    language: Mapped[str] = mapped_column(
        String(20),
        nullable=False,
        default="en",
    )
    temperature: Mapped[float] = mapped_column(
        Float,
        nullable=False,
        default=0.3,
    )
    max_tokens: Mapped[int] = mapped_column(
        Integer,
        nullable=False,
        default=60,
    )
    rag_enabled: Mapped[bool] = mapped_column(
        Boolean,
        nullable=False,
        default=_default_rag_enabled,
        server_default="0",
    )
    retrieval_top_k: Mapped[int] = mapped_column(
        Integer,
        nullable=False,
        default=_default_retrieval_top_k,
        server_default="3",
    )
    retrieval_min_similarity: Mapped[float] = mapped_column(
        Float,
        nullable=False,
        default=_default_retrieval_min_similarity,
        server_default="0.5",
    )
    rag_context_token_budget: Mapped[int] = mapped_column(
        Integer,
        nullable=False,
        default=_default_rag_context_token_budget,
        server_default="700",
    )
    knowledge_response_policy: Mapped[str] = mapped_column(
        String(32),
        nullable=False,
        default=_default_knowledge_response_policy,
        server_default="knowledge_only",
    )
    tools_enabled: Mapped[bool] = mapped_column(
        Boolean,
        nullable=False,
        default=False,
        server_default="0",
    )
    max_tool_calls_per_turn: Mapped[int] = mapped_column(
        Integer,
        nullable=False,
        default=3,
        server_default="3",
    )
    tool_execution_policy: Mapped[str] = mapped_column(
        String(32),
        nullable=False,
        default="confirm_side_effects",
        server_default="confirm_side_effects",
    )
    is_active: Mapped[bool] = mapped_column(
        Boolean,
        nullable=False,
        default=True,
        index=True,
    )
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        nullable=False,
        default=utc_now,
    )
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        nullable=False,
        default=utc_now,
        onupdate=utc_now,
    )

    owner: Mapped[User | None] = relationship(
        "User",
        back_populates="agents",
    )
    sessions: Mapped[list[ConversationSession]] = relationship(
        "ConversationSession",
        back_populates="agent",
        passive_deletes=True,
    )
    knowledge_base_links: Mapped[list[AgentKnowledgeBase]] = relationship(
        "AgentKnowledgeBase",
        back_populates="agent",
        cascade="all, delete-orphan",
        passive_deletes=True,
    )
    tool_links: Mapped[list[AgentTool]] = relationship(
        "AgentTool",
        back_populates="agent",
        cascade="all, delete-orphan",
        passive_deletes=True,
    )

    def __repr__(self) -> str:
        """Return safe representation without exposing system_prompt."""
        return (
            f"Agent(id={self.id!r}, name={self.name!r}, "
            f"is_active={self.is_active!r})"
        )
