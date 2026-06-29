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

A FakeKnowledgeStore is substituted for ``get_knowledge_adapter()`` so no
real SQLite database is created during wiring tests.

Test classes:
    TestBuildOrchestratorReturnsCorrectType  — return type
    TestBuildOrchestratorInjectsPlanner      — planner is wired
    TestBuildOrchestratorInjectsExecutor     — executor is wired
    TestBuildOrchestratorRegistersAllTools   — all 5 tools present
    TestBuildOrchestratorIsolation           — two calls → independent objects
    TestBuildOrchestratorKnowledgeAgent      — KnowledgeAgent wiring
    TestBuildOrchestratorKnowledgeStore      — real store injected and shared
    TestDomainKnowledgeEnum                  — Domain.KNOWLEDGE value
"""

from __future__ import annotations

import sys
import types
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

# ── Ensure pyperclip is importable ───────────────────────────────────────────
if "pyperclip" not in sys.modules:
    try:
        import importlib as _importlib
        _importlib.import_module("pyperclip")
    except ModuleNotFoundError:
        class _PyperclipException(Exception):
            """Stub matching pyperclip.PyperclipException."""

        _pyperclip_stub = types.ModuleType("pyperclip")
        _pyperclip_stub.copy = MagicMock()
        _pyperclip_stub.paste = MagicMock(return_value="")
        _pyperclip_stub.PyperclipException = _PyperclipException
        sys.modules["pyperclip"] = _pyperclip_stub

# Safe to import tool-layer symbols now
from paios.agents.planner import PlannerAgent
from paios.core.ports.knowledge_store import KnowledgeStorePort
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


# ── Fake KnowledgeStore ───────────────────────────────────────────────────────

class FakeKnowledgeStore(KnowledgeStorePort):
    """No-op store for wiring tests — implements every abstract method."""

    async def save_document(self, doc):
        return doc

    async def get_document_by_id(self, document_id):
        return None

    async def get_document_by_path(self, file_path):
        return None

    async def list_documents(self):
        return []

    async def delete_document(self, document_id):
        return False

    async def save_chunk(self, chunk):
        return chunk

    async def get_chunks_for_document(self, document_id, limit=500):
        return []

    async def health_check(self):
        return True


# ── Helper ────────────────────────────────────────────────────────────────────

async def _build(
    fake_provider: FakeLLMProvider | None = None,
    fake_store: FakeKnowledgeStore | None = None,
) -> Orchestrator:
    """
    Await ``build_orchestrator()`` with external dependencies patched so no
    real LM Studio connection or SQLite database is created.
    """
    if fake_provider is None:
        fake_provider = FakeLLMProvider()
    if fake_store is None:
        fake_store = FakeKnowledgeStore()

    with (
        patch("paios.cli.app.get_llm_provider", return_value=fake_provider),
        patch(
            "paios.adapters.knowledge.factory.get_knowledge_adapter",
            new=AsyncMock(return_value=fake_store),
        ),
    ):
        from paios.cli.app import build_orchestrator
        return await build_orchestrator()


# ── Tests ─────────────────────────────────────────────────────────────────────

class TestBuildOrchestratorReturnsCorrectType:
    """build_orchestrator() must return a fully-constructed Orchestrator."""

    @pytest.mark.asyncio
    async def test_returns_orchestrator_instance(self) -> None:
        assert isinstance(await _build(), Orchestrator)

    @pytest.mark.asyncio
    async def test_return_is_not_none(self) -> None:
        assert await _build() is not None


class TestBuildOrchestratorInjectsPlanner:
    """The planner injected into the orchestrator must be a PlannerAgent."""

    @pytest.mark.asyncio
    async def test_planner_is_not_none(self) -> None:
        assert (await _build())._planner is not None

    @pytest.mark.asyncio
    async def test_planner_is_planner_agent(self) -> None:
        assert isinstance((await _build())._planner, PlannerAgent)

    @pytest.mark.asyncio
    async def test_planner_name_is_planner(self) -> None:
        assert (await _build())._planner.name == "planner"


class TestBuildOrchestratorInjectsExecutor:
    """The executor injected into the orchestrator must be a TaskExecutor."""

    @pytest.mark.asyncio
    async def test_executor_is_not_none(self) -> None:
        assert (await _build())._executor is not None

    @pytest.mark.asyncio
    async def test_executor_is_task_executor(self) -> None:
        assert isinstance((await _build())._executor, TaskExecutor)


class TestBuildOrchestratorRegistersAllTools:
    """All five Phase-3 tools must be registered in the executor's registry."""

    async def _registry(self) -> ToolRegistry:
        return (await _build())._executor._registry

    @pytest.mark.asyncio
    async def test_registry_is_tool_registry(self) -> None:
        assert isinstance(await self._registry(), ToolRegistry)

    @pytest.mark.asyncio
    async def test_all_five_tools_registered(self) -> None:
        assert (await self._registry()).tool_count == 5

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        "tool_name", ["calculator", "file_tool", "timer", "clipboard", "system_tool"]
    )
    async def test_individual_tool_is_present(self, tool_name: str) -> None:
        registry = await self._registry()
        registered_names = {t.name for t in registry._tools.values()}
        assert tool_name in registered_names


class TestBuildOrchestratorIsolation:
    """Two calls to build_orchestrator() must produce independent objects."""

    @pytest.mark.asyncio
    async def test_two_calls_return_different_orchestrators(self) -> None:
        assert await _build() is not await _build()

    @pytest.mark.asyncio
    async def test_two_calls_return_different_planners(self) -> None:
        assert (await _build())._planner is not (await _build())._planner

    @pytest.mark.asyncio
    async def test_two_calls_return_different_executors(self) -> None:
        assert (await _build())._executor is not (await _build())._executor

    @pytest.mark.asyncio
    async def test_two_calls_return_different_registries(self) -> None:
        assert (
            (await _build())._executor._registry
            is not (await _build())._executor._registry
        )


class TestBuildOrchestratorKnowledgeAgent:
    """KnowledgeAgent must be wired and registered for Domain.KNOWLEDGE."""

    @pytest.mark.asyncio
    async def test_orchestrator_has_agent_registry(self) -> None:
        assert (await _build())._registry is not None

    @pytest.mark.asyncio
    async def test_agent_registry_has_knowledge_domain(self) -> None:
        from paios.orchestrator.router import Domain
        assert (await _build())._registry.has(Domain.KNOWLEDGE)

    @pytest.mark.asyncio
    async def test_knowledge_agent_is_knowledge_agent_type(self) -> None:
        from paios.agents.knowledge_agent import KnowledgeAgent
        from paios.orchestrator.router import Domain
        agent = (await _build())._registry.get(Domain.KNOWLEDGE)
        assert isinstance(agent, KnowledgeAgent)

    @pytest.mark.asyncio
    async def test_knowledge_agent_name(self) -> None:
        from paios.orchestrator.router import Domain
        agent = (await _build())._registry.get(Domain.KNOWLEDGE)
        assert agent.name == "knowledge_agent"

    @pytest.mark.asyncio
    async def test_knowledge_agent_has_pipeline(self) -> None:
        from paios.core.services.knowledge_pipeline import KnowledgePipelineService
        from paios.orchestrator.router import Domain
        agent = (await _build())._registry.get(Domain.KNOWLEDGE)
        assert isinstance(agent._pipeline, KnowledgePipelineService)

    @pytest.mark.asyncio
    async def test_knowledge_agent_pipeline_has_plain_text_ingester(self) -> None:
        from paios.adapters.ingester.plain_text_ingester import PlainTextIngesterAdapter
        from paios.orchestrator.router import Domain
        agent = (await _build())._registry.get(Domain.KNOWLEDGE)
        assert isinstance(agent._pipeline._ingester, PlainTextIngesterAdapter)

    @pytest.mark.asyncio
    async def test_two_calls_return_different_knowledge_agents(self) -> None:
        from paios.orchestrator.router import Domain
        a = (await _build())._registry.get(Domain.KNOWLEDGE)
        b = (await _build())._registry.get(Domain.KNOWLEDGE)
        assert a is not b


class TestBuildOrchestratorKnowledgeStore:
    """
    The real KnowledgeStore must be injected and shared between
    KnowledgePipelineService and KnowledgeAgent (same instance).
    """

    @pytest.mark.asyncio
    async def test_store_is_injected_into_pipeline(self) -> None:
        from paios.orchestrator.router import Domain
        fake_store = FakeKnowledgeStore()
        orch = await _build(fake_store=fake_store)
        agent = orch._registry.get(Domain.KNOWLEDGE)
        assert agent._pipeline._store is fake_store

    @pytest.mark.asyncio
    async def test_store_is_injected_into_agent(self) -> None:
        from paios.orchestrator.router import Domain
        fake_store = FakeKnowledgeStore()
        orch = await _build(fake_store=fake_store)
        agent = orch._registry.get(Domain.KNOWLEDGE)
        assert agent._store is fake_store

    @pytest.mark.asyncio
    async def test_pipeline_and_agent_share_same_store_instance(self) -> None:
        from paios.orchestrator.router import Domain
        orch = await _build()
        agent = orch._registry.get(Domain.KNOWLEDGE)
        assert agent._store is agent._pipeline._store


class TestDomainKnowledgeEnum:
    """Domain.KNOWLEDGE must exist and have the right value."""

    def test_knowledge_domain_exists(self) -> None:
        from paios.orchestrator.router import Domain
        assert hasattr(Domain, "KNOWLEDGE")

    def test_knowledge_domain_value(self) -> None:
        from paios.orchestrator.router import Domain
        assert Domain.KNOWLEDGE.value == "knowledge"
