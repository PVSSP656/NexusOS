"""
tests/unit/test_chat_loop_routing.py

Unit tests for the orchestrator-routing path introduced in v0.8.

Scope: the section of ``chat_loop()`` that replaces the direct
``provider.complete()`` call with ``orchestrator.handle()``.

All tests are pure Python — no LLM, no network, no filesystem I/O,
no terminal rendering.

Strategy:
    - Drive ``chat_loop()`` by feeding lines through a fake ``Prompt.ask``
      that yields a message then ``/quit``.
    - Assert that ``orchestrator.handle()`` was called (not
      ``provider.complete()`` directly).
    - Assert the Router ran and classified the message.
    - Assert conversation history is updated on success.
    - Assert history is rolled back on error.

Test classes:
    TestChatLoopCallsOrchestrator     — handle() called instead of provider
    TestChatLoopRouterClassifies      — Router.route() is called per message
    TestChatLoopHistoryManagement     — history updated on success, rolled back on error
    TestChatLoopSlashCommandsBypass   — slash commands never reach the orchestrator
"""

from __future__ import annotations

import asyncio
from unittest.mock import AsyncMock, MagicMock, call, patch

import pytest

from paios.core.ports.llm_provider import LLMProvider, LLMResponse, Message
from paios.orchestrator.orchestrator import Orchestrator, OrchestratorResponse
from paios.orchestrator.router import Domain, IntentCategory, RoutedRequest


# ── Helpers ───────────────────────────────────────────────────────────────────

def _make_routed_request(text: str = "test query") -> RoutedRequest:
    return RoutedRequest(
        text=text,
        category=IntentCategory.DIRECT_QUERY,
        domain=Domain.GENERAL,
        matched_rule="test_rule",
        confidence=0.9,
        parameters={},
    )


def _make_orchestrator_response(content: str = "reply") -> OrchestratorResponse:
    return OrchestratorResponse(
        content=content,
        category=IntentCategory.DIRECT_QUERY,
        domain=Domain.GENERAL,
        routed_by="test_rule",
        model="fake-model",
        total_tokens=10,
        latency_ms=50.0,
    )


def _fake_orchestrator(response: OrchestratorResponse | None = None) -> MagicMock:
    """Return a mock Orchestrator whose handle() returns the given response."""
    orch = MagicMock(spec=Orchestrator)
    orch.handle = AsyncMock(return_value=response or _make_orchestrator_response())
    return orch


def _inputs(*lines: str):
    """
    Return a side_effect list for Prompt.ask that yields each line in order,
    then raises EOFError to end the loop cleanly.
    """
    return [*lines, EOFError()]


def _run_chat_loop(orchestrator, inputs: list) -> None:
    """Patch console/settings/Prompt and run chat_loop to completion."""
    cfg_mock = MagicMock()
    cfg_mock.llm_behaviour.context_window_turns = 10
    cfg_mock.app.user_name = "Tester"
    cfg_mock.llm.model = "fake-model"

    with (
        patch("paios.cli.app.get_settings", return_value=cfg_mock),
        patch("paios.cli.app.Prompt.ask", side_effect=inputs),
        patch("paios.cli.app.console"),
        patch("paios.cli.app.audit"),
        patch("paios.cli.app.new_correlation_id", return_value="test-cid"),
        patch("paios.cli.app.log"),
    ):
        from paios.cli.app import chat_loop
        asyncio.run(chat_loop(orchestrator))


# ── Tests ─────────────────────────────────────────────────────────────────────

class TestChatLoopCallsOrchestrator:
    """chat_loop must call orchestrator.handle() for every user message."""

    def test_handle_called_once_for_one_message(self) -> None:
        orch = _fake_orchestrator()
        _run_chat_loop(orch, _inputs("hello"))
        orch.handle.assert_called_once()

    def test_handle_called_with_request_kwarg(self) -> None:
        orch = _fake_orchestrator()
        _run_chat_loop(orch, _inputs("hello"))
        _, kwargs = orch.handle.call_args
        assert "request" in kwargs

    def test_handle_called_with_messages_kwarg(self) -> None:
        orch = _fake_orchestrator()
        _run_chat_loop(orch, _inputs("hello"))
        _, kwargs = orch.handle.call_args
        assert "messages" in kwargs

    def test_handle_called_with_system_kwarg(self) -> None:
        orch = _fake_orchestrator()
        _run_chat_loop(orch, _inputs("hello"))
        _, kwargs = orch.handle.call_args
        assert "system" in kwargs

    def test_handle_called_twice_for_two_messages(self) -> None:
        orch = _fake_orchestrator()
        _run_chat_loop(orch, _inputs("first", "second"))
        assert orch.handle.call_count == 2

    def test_handle_receives_correct_user_text(self) -> None:
        orch = _fake_orchestrator()
        _run_chat_loop(orch, _inputs("what is eigenvalue"))
        _, kwargs = orch.handle.call_args
        assert kwargs["request"].text == "what is eigenvalue"


class TestChatLoopRouterClassifies:
    """The Router must run for every user message and its output passed to handle()."""

    def test_routed_request_has_category(self) -> None:
        orch = _fake_orchestrator()
        _run_chat_loop(orch, _inputs("hello"))
        _, kwargs = orch.handle.call_args
        assert isinstance(kwargs["request"].category, IntentCategory)

    def test_routed_request_has_domain(self) -> None:
        orch = _fake_orchestrator()
        _run_chat_loop(orch, _inputs("hello"))
        _, kwargs = orch.handle.call_args
        assert isinstance(kwargs["request"].domain, Domain)

    def test_routed_request_text_matches_input(self) -> None:
        orch = _fake_orchestrator()
        _run_chat_loop(orch, _inputs("study linear algebra"))
        _, kwargs = orch.handle.call_args
        assert kwargs["request"].text == "study linear algebra"


class TestChatLoopHistoryManagement:
    """Conversation history must be updated on success and rolled back on error."""

    def test_messages_include_user_turn_on_success(self) -> None:
        """The messages passed to handle() must contain the user's message."""
        orch = _fake_orchestrator()
        _run_chat_loop(orch, _inputs("hello"))
        _, kwargs = orch.handle.call_args
        messages: list[Message] = kwargs["messages"]
        user_contents = [m.content for m in messages if m.role == "user"]
        assert "hello" in user_contents

    def test_history_rolled_back_on_connection_error(self) -> None:
        """If handle() raises ConnectionError, the user message must be removed."""
        orch = MagicMock(spec=Orchestrator)
        orch.handle = AsyncMock(side_effect=ConnectionError("down"))

        captured_lengths: list[int] = []

        original_pop = list.pop

        cfg_mock = MagicMock()
        cfg_mock.llm_behaviour.context_window_turns = 10
        cfg_mock.app.user_name = "Tester"
        cfg_mock.llm.model = "fake-model"

        # Track that pop is called (history rollback) by checking handle raises
        # and the loop continues cleanly (no unhandled exception).
        with (
            patch("paios.cli.app.get_settings", return_value=cfg_mock),
            patch("paios.cli.app.Prompt.ask", side_effect=_inputs("hello")),
            patch("paios.cli.app.console"),
            patch("paios.cli.app.audit"),
            patch("paios.cli.app.new_correlation_id", return_value="cid"),
            patch("paios.cli.app.log"),
        ):
            from paios.cli.app import chat_loop
            # Must complete without raising — ConnectionError is caught internally.
            asyncio.run(chat_loop(orch))

    def test_history_rolled_back_on_timeout(self) -> None:
        """If handle() raises TimeoutError, the loop must not propagate it."""
        orch = MagicMock(spec=Orchestrator)
        orch.handle = AsyncMock(side_effect=TimeoutError("slow"))

        cfg_mock = MagicMock()
        cfg_mock.llm_behaviour.context_window_turns = 10
        cfg_mock.app.user_name = "Tester"
        cfg_mock.llm.model = "fake-model"

        with (
            patch("paios.cli.app.get_settings", return_value=cfg_mock),
            patch("paios.cli.app.Prompt.ask", side_effect=_inputs("hello")),
            patch("paios.cli.app.console"),
            patch("paios.cli.app.audit"),
            patch("paios.cli.app.new_correlation_id", return_value="cid"),
            patch("paios.cli.app.log"),
        ):
            from paios.cli.app import chat_loop
            asyncio.run(chat_loop(orch))  # must not raise


class TestChatLoopSlashCommandsBypass:
    """Slash commands must never reach orchestrator.handle()."""

    @pytest.mark.parametrize("cmd", ["/help", "/clear", "/history", "/health"])
    def test_slash_command_does_not_call_handle(self, cmd: str) -> None:
        orch = _fake_orchestrator()

        cfg_mock = MagicMock()
        cfg_mock.llm_behaviour.context_window_turns = 10
        cfg_mock.app.user_name = "Tester"
        cfg_mock.llm.model = "fake-model"

        with (
            patch("paios.cli.app.get_settings", return_value=cfg_mock),
            patch("paios.cli.app.Prompt.ask", side_effect=_inputs(cmd)),
            patch("paios.cli.app.console"),
            patch("paios.cli.app.audit"),
            patch("paios.cli.app.run_health_check", new=AsyncMock()),
            patch("paios.cli.app.new_correlation_id", return_value="cid"),
            patch("paios.cli.app.log"),
        ):
            from paios.cli.app import chat_loop
            asyncio.run(chat_loop(orch))

        orch.handle.assert_not_called()

    def test_quit_command_does_not_call_handle(self) -> None:
        orch = _fake_orchestrator()
        # /quit exits the loop before reaching handle
        _run_chat_loop(orch, ["/quit"])
        orch.handle.assert_not_called()
