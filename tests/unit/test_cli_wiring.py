"""
tests/unit/test_cli_wiring.py

Unit tests for the CLI component-wiring introduced in Phase 3.5.

Scope: ``build_orchestrator()`` in ``paios.cli.app``.

All tests are pure Python — no LLM, no network, no filesystem I/O.

``pyperclip`` is not available in the test environment (it requires a
desktop clipboard service).  We stub it in ``sys.modules`` before any
import of ``ClipboardTool`` so collection succeeds unconditionally.

A FakeLLMProvider is substituted for ``get_llm_provider()`` via
``unittest.mock.patch`` so no real LM Studio connection is attempted.

Test classes:
    TestBuildOrchestratorReturnsCorrectType  — return type
    TestBuildOrchestratorInjectsPlanner      — planner is wired
    TestBuildOrchestratorInjectsExecutor     — executor is wired
    TestBuildOrchestratorRegistersAllTools   — all 5 tools present
    TestBuildOrchestratorIsolation           — two calls → independent objects
"""

from __future__ import annotations

import sys
import types
from unittest.mock import MagicMock, patch

import pytest

# ── Ensure pyperclip is importable ───────────────────────────────────────────
# ClipboardTool does `import pyperclip` at module level and catches
# `pyperclip.PyperclipException` at runtime.  Any stub placed in
# sys.modules here must be *complete*: it must expose every attribute that
# clipboard.py (and test_clipboard_tool.py) references, or it will
# corrupt those tests when they run later in the same pytest process.
#
# Strategy: if the real package is already installed, do nothing — let
# Python import it normally.  Only create a stub when the package is
# genuinely absent from the environment.
if "pyperclip" not in sys.modules:
    try:
        import importlib as _importlib
        _importlib.import_module("pyperclip")
    except ModuleNotFoundError:
        # Real package not installed: build a complete stub that satisfies
        # every attribute reference in clipboard.py and test_clipboard_tool.py.
        class _PyperclipException(Exception):
            """Stub matching pyperclip.PyperclipException."""

        _pyperclip_stub = types.ModuleType("pyperclip")
        _pyperclip_stub.copy = MagicMock()
        _pyperclip_stub.paste = MagicMock(return_value="")
        _pyperclip_stub.PyperclipException = _PyperclipException
        sys.modules["pyperclip"] = _pyperclip_stub

# Safe to import tool-layer symbols now
from paios.agents.planner import PlannerAgent
from paios.core.ports.llm_provider import LLMProvider, LLMResponse, Message
from paios.orchestrator.orchestrator import Orchestrator
from paios.orchestrator.task_executor import TaskExecutor
from paios.tools.registry import ToolRegistry


# ── Fake LLM provider ────────────────────────────────────────────────────────

class FakeLLMProvider(LLMProvider):
    async def complete(
        self,
        messages: list[Message],
        system: str = "",
        temperature: float | None = None,
        max_tokens: int | None = None,
        **kwargs,
    ) -> LLMResponse:
        return LLMResponse(
            content="fake", model="fake-model",
            prompt_tokens=1, completion_tokens=1, latency_ms=1.0,
        )

    async def health_check(self) -> bool:
        return True

    @property
    def model_name(self) -> str:
        return "fake-model"


# ── Helper ────────────────────────────────────────────────────────────────────

def _build(fake_provider: FakeLLMProvider | None = None) -> Orchestrator:
    """
    Call ``build_orchestrator()`` with ``get_llm_provider`` patched so no
    real LM Studio connection is attempted.
    """
    if fake_provider is None:
        fake_provider = FakeLLMProvider()
    with patch("paios.cli.app.get_llm_provider", return_value=fake_provider):
        from paios.cli.app import build_orchestrator
        return build_orchestrator()


# ── Tests ─────────────────────────────────────────────────────────────────────

class TestBuildOrchestratorReturnsCorrectType:
    """build_orchestrator() must return a fully-constructed Orchestrator."""

    def test_returns_orchestrator_instance(self) -> None:
        assert isinstance(_build(), Orchestrator)

    def test_return_is_not_none(self) -> None:
        assert _build() is not None


class TestBuildOrchestratorInjectsPlanner:
    """The planner injected into the orchestrator must be a PlannerAgent."""

    def test_planner_is_not_none(self) -> None:
        assert _build()._planner is not None

    def test_planner_is_planner_agent(self) -> None:
        assert isinstance(_build()._planner, PlannerAgent)

    def test_planner_name_is_planner(self) -> None:
        assert _build()._planner.name == "planner"


class TestBuildOrchestratorInjectsExecutor:
    """The executor injected into the orchestrator must be a TaskExecutor."""

    def test_executor_is_not_none(self) -> None:
        assert _build()._executor is not None

    def test_executor_is_task_executor(self) -> None:
        assert isinstance(_build()._executor, TaskExecutor)


class TestBuildOrchestratorRegistersAllTools:
    """All five Phase-3 tools must be registered in the executor's registry."""

    def _registry(self) -> ToolRegistry:
        return _build()._executor._registry

    def test_registry_is_tool_registry(self) -> None:
        assert isinstance(self._registry(), ToolRegistry)

    def test_all_five_tools_registered(self) -> None:
        assert self._registry().tool_count == 5

    @pytest.mark.parametrize(
        "tool_name", ["calculator", "file_tool", "timer", "clipboard", "system_tool"]
    )
    def test_individual_tool_is_present(self, tool_name: str) -> None:
        registry = self._registry()
        registered_names = {t.name for t in registry._tools.values()}
        assert tool_name in registered_names


class TestBuildOrchestratorIsolation:
    """Two calls to build_orchestrator() must produce independent objects."""

    def test_two_calls_return_different_orchestrators(self) -> None:
        assert _build() is not _build()

    def test_two_calls_return_different_planners(self) -> None:
        assert _build()._planner is not _build()._planner

    def test_two_calls_return_different_executors(self) -> None:
        assert _build()._executor is not _build()._executor

    def test_two_calls_return_different_registries(self) -> None:
        assert _build()._executor._registry is not _build()._executor._registry
