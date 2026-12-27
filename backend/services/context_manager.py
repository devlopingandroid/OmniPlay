"""Bounded conversation context builder for stateless Ollama inference calls."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
import math
from typing import Any

from backend.core.config import Settings, get_settings


class ContextOverflowError(ValueError):
    """Raised when system instructions and current user message exceed context budget."""


_IDENTITY_RULE_SUFFIX = (
    " When greeted or asked who the user is speaking with or what your name is, "
    "clearly introduce yourself using your configured assistant name (not the company or platform name alone). "
    "Your name belongs only to you as the assistant, never to the user. "
    "Always recall the user's name and details if the user shared them earlier in this conversation; "
    "if the user has not provided their name in this conversation, say you do not know the user's name. "
    "If a spoken name or technical term seems unclear, ask for clarification or spelling instead of guessing."
)


def apply_assistant_identity_boundary(system_prompt: str) -> str:
    """Append an explicit assistant-vs-user identity rule to persona system prompts."""
    lower = system_prompt.lower()
    if (
        _IDENTITY_RULE_SUFFIX.strip().lower() in lower
        or "user's name" in lower
        or "user name" in lower
        or "assistant identity" in lower
    ):
        return system_prompt
    if "you are " in lower or "assistant" in lower:
        return f"{system_prompt.rstrip()}{_IDENTITY_RULE_SUFFIX}"
    return system_prompt


@dataclass(frozen=True)
class BuiltContext:
    """Bounded Ollama message payload and token-budget estimation metadata."""

    messages: list[dict[str, str]]
    estimated_prompt_tokens: int
    prompt_budget_tokens: int
    included_history_messages: int
    trimmed_history_messages: int
    retrieved_context_tokens: int = 0
    is_token_count_estimated: bool = True


class ContextManager:
    """Constructs bounded Ollama message lists from persisted session history.

    Token counts are conservative character-based estimates rather than exact
    model tokenizer counts (`is_token_count_estimated=True`). Oldest complete
    turns are trimmed first without deleting any records from SQLite.
    """

    def __init__(
        self,
        *,
        context_size: int | None = None,
        max_history_turns: int | None = None,
        chars_per_token: float | None = None,
        safety_margin_tokens: int | None = None,
        settings: Settings | None = None,
    ) -> None:
        active = settings or get_settings()
        self.context_size = (
            context_size if context_size is not None else active.LLM_CONTEXT_SIZE
        )
        self.max_history_turns = (
            max_history_turns
            if max_history_turns is not None
            else active.CONTEXT_MAX_HISTORY_TURNS
        )
        self.chars_per_token = (
            chars_per_token
            if chars_per_token is not None
            else active.CONTEXT_CHARS_PER_TOKEN
        )
        self.safety_margin_tokens = (
            safety_margin_tokens
            if safety_margin_tokens is not None
            else active.CONTEXT_SAFETY_MARGIN_TOKENS
        )

    def estimate_message_tokens(self, role: str, content: str) -> int:
        """Conservatively estimate token count for a single chat message."""
        divisor = max(1.0, self.chars_per_token)
        # Include 6 tokens per message for chat role/formatting overhead.
        return max(1, math.ceil(len(content) / divisor)) + 6

    @staticmethod
    def _extract_role_content(item: Any) -> tuple[str, str]:
        if isinstance(item, dict):
            return str(item["role"]), str(item["content"])
        return str(item.role), str(item.content)

    @staticmethod
    def _group_into_turns(
        items: Sequence[tuple[str, str]],
    ) -> list[list[tuple[str, str]]]:
        """Group chronological (user, assistant) pairs into complete turns."""
        turns: list[list[tuple[str, str]]] = []
        idx = 0
        total = len(items)
        while idx < total:
            role, content = items[idx]
            if (
                role == "user"
                and idx + 1 < total
                and items[idx + 1][0] == "assistant"
            ):
                turns.append([(role, content), items[idx + 1]])
                idx += 2
            else:
                turns.append([(role, content)])
                idx += 1
        return turns

    def build(
        self,
        *,
        system_prompt: str,
        history_messages: Sequence[Any],
        current_user_message: str,
        knowledge_context: str | None = None,
        max_output_tokens: int = 60,
        context_size: int | None = None,
        max_history_turns: int | None = None,
    ) -> BuiltContext:
        """Build bounded Ollama messages preserving system prompt, knowledge boundary, and current message."""
        effective_ctx = context_size if context_size is not None else self.context_size
        effective_max_turns = (
            max_history_turns
            if max_history_turns is not None
            else self.max_history_turns
        )

        prompt_budget = (
            effective_ctx - max_output_tokens - self.safety_margin_tokens
        )
        if prompt_budget <= 0:
            raise ContextOverflowError(
                "Configured LLM context size is too small for output and safety margin."
            )

        system_tokens = self.estimate_message_tokens("system", system_prompt)
        user_tokens = self.estimate_message_tokens("user", current_user_message)
        knowledge_tokens = (
            self.estimate_message_tokens("system", knowledge_context)
            if knowledge_context and knowledge_context.strip()
            else 0
        )
        mandatory_tokens = system_tokens + user_tokens + knowledge_tokens

        if mandatory_tokens > prompt_budget:
            if knowledge_tokens > 0 and system_tokens + user_tokens <= prompt_budget:
                # Trim oversized knowledge context safely instead of crashing the turn.
                knowledge_context = None
                knowledge_tokens = 0
                mandatory_tokens = system_tokens + user_tokens
            else:
                raise ContextOverflowError(
                    "System prompt and current message exceed the available LLM context budget."
                )

        remaining_budget = prompt_budget - mandatory_tokens

        # Exclude any stored 'system' rows; system instructions come from agent snapshot.
        conversational_history: list[tuple[str, str]] = []
        for item in history_messages:
            role, content = self._extract_role_content(item)
            if role in ("user", "assistant") and content.strip():
                conversational_history.append((role, content))

        total_history_count = len(conversational_history)
        turns = self._group_into_turns(conversational_history)

        if effective_max_turns <= 0:
            turns = []
        elif len(turns) > effective_max_turns:
            turns = turns[-effective_max_turns:]

        turn_costs = [
            sum(self.estimate_message_tokens(r, c) for r, c in turn)
            for turn in turns
        ]
        total_history_tokens = sum(turn_costs)

        # Trim oldest complete turns first until remaining budget is satisfied.
        while turns and total_history_tokens > remaining_budget:
            turns.pop(0)
            removed_cost = turn_costs.pop(0)
            total_history_tokens -= removed_cost

        selected_history: list[dict[str, str]] = [
            {"role": role, "content": content}
            for turn in turns
            for role, content in turn
        ]

        messages: list[dict[str, str]] = [
            {"role": "system", "content": system_prompt},
        ]
        if knowledge_context and knowledge_context.strip():
            messages.append({"role": "system", "content": knowledge_context})
        messages.extend(selected_history)
        messages.append({"role": "user", "content": current_user_message})

        included_count = len(selected_history)
        trimmed_count = total_history_count - included_count

        return BuiltContext(
            messages=messages,
            estimated_prompt_tokens=mandatory_tokens + total_history_tokens,
            prompt_budget_tokens=prompt_budget,
            included_history_messages=included_count,
            trimmed_history_messages=trimmed_count,
            retrieved_context_tokens=knowledge_tokens,
            is_token_count_estimated=True,
        )
