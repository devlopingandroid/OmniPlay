"""Unit tests for ContextManager bounded history and token-budget trimming."""

from types import SimpleNamespace

import pytest

from backend.services.context_manager import (
    ContextManager,
    ContextOverflowError,
    apply_assistant_identity_boundary,
)


def _msg(role: str, content: str):
    return SimpleNamespace(role=role, content=content)


def test_context_construction_preserves_system_prompt_and_order() -> None:
    """Verify system prompt, chronological history, and single current user message."""
    cm = ContextManager(
        context_size=2048,
        max_history_turns=10,
        chars_per_token=3.5,
        safety_margin_tokens=64,
    )
    history = [
        _msg("system", "Injected rogue system message should be ignored."),
        _msg("user", "My name is Yash."),
        _msg("assistant", "Nice to meet you, Yash."),
    ]

    built = cm.build(
        system_prompt="You are Ava, a concise voice assistant.",
        history_messages=history,
        current_user_message="What is my name?",
        max_output_tokens=60,
    )

    assert built.is_token_count_estimated is True
    assert built.messages == [
        {"role": "system", "content": "You are Ava, a concise voice assistant."},
        {"role": "user", "content": "My name is Yash."},
        {"role": "assistant", "content": "Nice to meet you, Yash."},
        {"role": "user", "content": "What is my name?"},
    ]
    assert built.included_history_messages == 2
    assert built.trimmed_history_messages == 0
    # Ensure current user message appears exactly once at the end
    assert sum(1 for m in built.messages if m["content"] == "What is my name?") == 1


def test_context_trims_oldest_complete_turns_when_exceeding_max_turns_or_budget() -> None:
    """Verify oldest complete turns are dropped first without truncating system prompt."""
    cm = ContextManager(
        context_size=150,
        max_history_turns=3,
        chars_per_token=3.5,
        safety_margin_tokens=20,
    )
    history = [
        _msg("user", "Turn 1 user question with some extra words."),
        _msg("assistant", "Turn 1 assistant answer with some extra words."),
        _msg("user", "Turn 2 user question with some extra words."),
        _msg("assistant", "Turn 2 assistant answer with some extra words."),
        _msg("user", "Turn 3 user question."),
        _msg("assistant", "Turn 3 assistant reply."),
    ]

    built = cm.build(
        system_prompt="System prompt.",
        history_messages=history,
        current_user_message="Latest question?",
        max_output_tokens=40,
    )

    # Budget = 200 - 40 - 20 = 140 estimated tokens; oldest turns trimmed first
    assert built.messages[0] == {"role": "system", "content": "System prompt."}
    assert built.messages[-1] == {"role": "user", "content": "Latest question?"}
    assert built.trimmed_history_messages > 0
    assert built.estimated_prompt_tokens <= built.prompt_budget_tokens
    # Complete turns kept: remaining history starts with a user role
    if len(built.messages) > 2:
        assert built.messages[1]["role"] == "user"


def test_context_max_history_turns_limit() -> None:
    """Verify max_history_turns bounds history even when token budget has room."""
    cm = ContextManager(
        context_size=4096,
        max_history_turns=1,
        chars_per_token=3.5,
        safety_margin_tokens=64,
    )
    history = [
        _msg("user", "First question"),
        _msg("assistant", "First answer"),
        _msg("user", "Second question"),
        _msg("assistant", "Second answer"),
    ]

    built = cm.build(
        system_prompt="System.",
        history_messages=history,
        current_user_message="Third question",
        max_output_tokens=60,
    )

    assert built.messages == [
        {"role": "system", "content": "System."},
        {"role": "user", "content": "Second question"},
        {"role": "assistant", "content": "Second answer"},
        {"role": "user", "content": "Third question"},
    ]
    assert built.included_history_messages == 2
    assert built.trimmed_history_messages == 2


def test_context_overflow_raises_when_mandatory_messages_exceed_budget() -> None:
    """Verify ContextOverflowError when system prompt + user message exceed budget."""
    cm = ContextManager(
        context_size=100,
        max_history_turns=5,
        chars_per_token=3.5,
        safety_margin_tokens=20,
    )
    with pytest.raises(ContextOverflowError):
        cm.build(
            system_prompt="A" * 400,
            history_messages=[],
            current_user_message="Hello",
            max_output_tokens=40,
        )


def test_apply_assistant_identity_boundary_preserves_sentinels_and_guards_personas() -> None:
    """Verify persona prompts gain assistant-vs-user identity boundary without mutating sentinels."""
    assert apply_assistant_identity_boundary("AGENT_B_SYS") == "AGENT_B_SYS"
    ava = apply_assistant_identity_boundary("You are Ava, a friendly voice assistant.")
    assert "assistant" in ava.lower()
    assert "user has not provided their name" in ava.lower()
    # Idempotent when applied twice
    assert apply_assistant_identity_boundary(ava) == ava
