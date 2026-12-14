"""Lightweight rule-based retrieval policy and bounded follow-up query builder."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
import re

_PUNCT_STRIP_RE = re.compile(r"^[\s.,!?;:\"'`~-]+|[\s.,!?;:\"'`~-]+$")

_PURE_PHATIC_PHRASES = frozenset(
    {
        "hi",
        "hello",
        "hey",
        "hi there",
        "hello there",
        "hey there",
        "good morning",
        "good afternoon",
        "good evening",
        "thanks",
        "thank you",
        "thank you very much",
        "ok",
        "okay",
        "bye",
        "goodbye",
        "see you",
    }
)

_FOLLOWUP_MARKERS = frozenset(
    {
        "it",
        "its",
        "that",
        "this",
        "they",
        "them",
        "those",
        "these",
        "there",
        "he",
        "she",
        "his",
        "her",
        "after",
        "instead",
        "about",
        "else",
        "more",
        "same",
        "what",
        "how",
    }
)


@dataclass(frozen=True)
class RetrievalPolicyDecision:
    """Deterministic decision on whether and how to query attached knowledge bases."""

    should_retrieve: bool
    reason: str
    retrieval_query: str


def is_pure_greeting(message: str) -> bool:
    """Return True only for short phatic greetings/acknowledgments without substantive questions."""
    raw = (message or "").strip()
    if not raw or "?" in raw:
        return False
    cleaned = _PUNCT_STRIP_RE.sub("", raw.lower())
    cleaned = " ".join(cleaned.split())
    return cleaned in _PURE_PHATIC_PHRASES


def build_retrieval_query(
    current_user_message: str,
    history_messages: Sequence[dict[str, str]] | None = None,
    *,
    max_chars: int = 1000,
) -> str:
    """Build a bounded search query incorporating minimal prior user context for follow-ups."""
    cleaned_current = " ".join((current_user_message or "").split()).strip()
    if not cleaned_current:
        return ""

    if not history_messages:
        return cleaned_current[:max_chars]

    words = [w.strip(".,!?;:\"'()") for w in cleaned_current.lower().split()]
    looks_like_followup = len(words) <= 9 and (
        any(w in _FOLLOWUP_MARKERS for w in words) or "?" in cleaned_current
    )
    if not looks_like_followup:
        return cleaned_current[:max_chars]

    prior_user_turns: list[str] = []
    for item in reversed(history_messages):
        role = item.get("role") if isinstance(item, dict) else getattr(item, "role", None)
        content = item.get("content") if isinstance(item, dict) else getattr(item, "content", "")
        if role == "user":
            text = " ".join(str(content or "").split()).strip()
            if text and text.lower() != cleaned_current.lower():
                prior_user_turns.append(text)
                if len(prior_user_turns) >= 1:
                    break

    if not prior_user_turns:
        return cleaned_current[:max_chars]

    combined = f"{prior_user_turns[0]} | {cleaned_current}"
    if len(combined) <= max_chars:
        return combined
    # Preserve the current query in full if combined exceeds limit.
    remaining = max(0, max_chars - len(cleaned_current) - 3)
    if remaining >= 16:
        return f"{prior_user_turns[0][:remaining]} | {cleaned_current}"
    return cleaned_current[:max_chars]


def evaluate_retrieval_policy(
    *,
    rag_enabled: bool,
    knowledge_response_policy: str,
    ready_chunk_count: int,
    current_user_message: str,
    history_messages: Sequence[dict[str, str]] | None = None,
    max_query_chars: int = 1000,
) -> RetrievalPolicyDecision:
    """Determine whether semantic retrieval executes for the current turn."""
    if not rag_enabled:
        return RetrievalPolicyDecision(
            should_retrieve=False,
            reason="disabled",
            retrieval_query="",
        )

    if ready_chunk_count <= 0:
        return RetrievalPolicyDecision(
            should_retrieve=False,
            reason="skipped_no_knowledge_base",
            retrieval_query="",
        )

    if is_pure_greeting(current_user_message):
        return RetrievalPolicyDecision(
            should_retrieve=False,
            reason="skipped_greeting",
            retrieval_query="",
        )

    query = build_retrieval_query(
        current_user_message,
        history_messages,
        max_chars=max_query_chars,
    )
    return RetrievalPolicyDecision(
        should_retrieve=True,
        reason="retrieve",
        retrieval_query=query,
    )
