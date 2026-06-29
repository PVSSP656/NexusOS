"""
tests/unit/test_base_agent_memory.py

Unit tests for Phase 4 memory injection into BaseAgent.

Scope: ``BaseAgent.__init__`` accepts an optional ``memory: MemoryPort``
parameter and stores it as ``self._memory``.  Subclasses that need memory
can access ``self._memory`` directly; those that do not are unaffected.

All tests are pure Python — no LLM, no network, no filesystem, no SQLite.

Test classes:
    TestBaseAgentMemoryParameter     — memory= accepted, stored, defaults None
    TestBaseAgentMemoryBackwardCompat — existing constructor signature unchanged
    TestBaseAgentMemorySubclassAccess — subclass can read self._memory
    TestPlannerAgentMemoryParam       — PlannerAgent inherits the parameter
"""

from __future__ import annotations

import pytest

from paios.agents.base import BaseAgent
from paios.core.domain.agent import AgentResponse
from paios.core.domain.memory import MemoryEntry, SessionRecord
from paios.core.ports.llm_provider import LLMProvider, LLMResponse, Message
from paios.core.ports.memory import MemoryPort


# ── Test doubles ──────────────────────────────────────────────────────────────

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
            content="ok", model="fake",
            prompt_tokens=1, completion_tokens=1, latency_ms=1.0,
        )

    async def health_check(self) -> bool:
        return True

    @property
    def model_name(self) -> str:
        return "fake"


class FakeMemoryPort(MemoryPort):
    """Minimal in-memory MemoryPort."""

    def __init__(self) -> None:
        self.saved_entries: list[MemoryEntry] = []

    async def save_entry(self, entry: MemoryEntry) -> MemoryEntry:
        entry.id = len(self.saved_entries) + 1
        self.saved_entries.append(entry)
        return entry

    async def save_session(self, record: SessionRecord) -> SessionRecord:
        record.id = 1
        return record

    async def get_recent_entries(
        self, limit: int = 20, entry_type: str | None = None
    ) -> list[MemoryEntry]:
        return []

    async def search_entries(self, query: str, limit: int = 10) -> list[MemoryEntry]:
        return []

    async def get_session_history(self, limit: int = 50) -> list[SessionRecord]:
        return []

    async def get_study_streak(self) -> int:
        return 0

    async def health_check(self) -> bool:
        return True


class ConcreteAgent(BaseAgent):
    """Minimal concrete subclass for testing BaseAgent behaviour."""

    @property
    def name(self) -> str:
        return "test_agent"

    @property
    def description(self) -> str:
        return "Test agent."

    @property
    def system_prompt(self) -> str:
        return "You are a test agent."

    async def _execute(
        self,
        user_text: str,
        history: list[Message],
        system: str,
    ) -> AgentResponse:
        return AgentResponse(
            content="done",
            agent_name=self.name,
            success=True,
        )

    def get_memory(self) -> MemoryPort | None:
        """Expose _memory for test assertions."""
        return self._memory


# ── Fixtures ──────────────────────────────────────────────────────────────────

@pytest.fixture
def fake_provider() -> FakeLLMProvider:
    return FakeLLMProvider()


@pytest.fixture
def fake_memory() -> FakeMemoryPort:
    return FakeMemoryPort()


# ── Tests: memory parameter on BaseAgent ─────────────────────────────────────

class TestBaseAgentMemoryParameter:
    """memory= is accepted, stored, and defaults to None."""

    def test_memory_defaults_to_none(self, fake_provider: FakeLLMProvider) -> None:
        agent = ConcreteAgent(provider=fake_provider)
        assert agent._memory is None

    def test_memory_stored_when_provided(
        self,
        fake_provider: FakeLLMProvider,
        fake_memory: FakeMemoryPort,
    ) -> None:
        agent = ConcreteAgent(provider=fake_provider, memory=fake_memory)
        assert agent._memory is fake_memory

    def test_memory_is_exact_object(
        self,
        fake_provider: FakeLLMProvider,
        fake_memory: FakeMemoryPort,
    ) -> None:
        agent = ConcreteAgent(provider=fake_provider, memory=fake_memory)
        assert agent._memory is fake_memory

    def test_memory_none_explicit(self, fake_provider: FakeLLMProvider) -> None:
        agent = ConcreteAgent(provider=fake_provider, memory=None)
        assert agent._memory is None

    def test_memory_accepts_memory_port_subtype(
        self,
        fake_provider: FakeLLMProvider,
        fake_memory: FakeMemoryPort,
    ) -> None:
        assert isinstance(fake_memory, MemoryPort)
        agent = ConcreteAgent(provider=fake_provider, memory=fake_memory)
        assert agent._memory is not None


# ── Tests: backward compatibility ─────────────────────────────────────────────

class TestBaseAgentMemoryBackwardCompat:
    """Adding memory= must not break any existing BaseAgent usage pattern."""

    def test_provider_only_still_works(self, fake_provider: FakeLLMProvider) -> None:
        agent = ConcreteAgent(provider=fake_provider)
        assert agent is not None

    def test_provider_attribute_still_set(
        self, fake_provider: FakeLLMProvider
    ) -> None:
        agent = ConcreteAgent(provider=fake_provider)
        assert agent._provider is fake_provider

    async def test_run_still_works_without_memory(
        self, fake_provider: FakeLLMProvider
    ) -> None:
        agent = ConcreteAgent(provider=fake_provider)
        result = await agent.run(user_text="hi", history=[])
        assert result.success is True

    async def test_run_still_works_with_memory(
        self,
        fake_provider: FakeLLMProvider,
        fake_memory: FakeMemoryPort,
    ) -> None:
        agent = ConcreteAgent(provider=fake_provider, memory=fake_memory)
        result = await agent.run(user_text="hi", history=[])
        assert result.success is True

    async def test_health_check_still_works(
        self, fake_provider: FakeLLMProvider
    ) -> None:
        agent = ConcreteAgent(provider=fake_provider)
        assert await agent.health_check() is True


# ── Tests: subclass memory access ─────────────────────────────────────────────

class TestBaseAgentMemorySubclassAccess:
    """Subclasses can read self._memory without any extra plumbing."""

    def test_subclass_can_read_memory_when_set(
        self,
        fake_provider: FakeLLMProvider,
        fake_memory: FakeMemoryPort,
    ) -> None:
        agent = ConcreteAgent(provider=fake_provider, memory=fake_memory)
        assert agent.get_memory() is fake_memory

    def test_subclass_gets_none_when_not_set(
        self, fake_provider: FakeLLMProvider
    ) -> None:
        agent = ConcreteAgent(provider=fake_provider)
        assert agent.get_memory() is None

    def test_two_agents_have_independent_memory(
        self,
        fake_provider: FakeLLMProvider,
    ) -> None:
        mem_a = FakeMemoryPort()
        mem_b = FakeMemoryPort()
        agent_a = ConcreteAgent(provider=fake_provider, memory=mem_a)
        agent_b = ConcreteAgent(provider=fake_provider, memory=mem_b)
        assert agent_a._memory is mem_a
        assert agent_b._memory is mem_b
        assert agent_a._memory is not agent_b._memory


# ── Tests: PlannerAgent inherits the parameter ────────────────────────────────

class TestPlannerAgentMemoryParam:
    """PlannerAgent inherits BaseAgent's memory parameter without change."""

    def test_planner_memory_defaults_to_none(
        self, fake_provider: FakeLLMProvider
    ) -> None:
        from paios.agents.planner import PlannerAgent
        planner = PlannerAgent(provider=fake_provider)
        assert planner._memory is None

    def test_planner_memory_stored_when_provided(
        self,
        fake_provider: FakeLLMProvider,
        fake_memory: FakeMemoryPort,
    ) -> None:
        from paios.agents.planner import PlannerAgent
        planner = PlannerAgent(provider=fake_provider, memory=fake_memory)
        assert planner._memory is fake_memory

    def test_planner_provider_unaffected(
        self, fake_provider: FakeLLMProvider
    ) -> None:
        from paios.agents.planner import PlannerAgent
        planner = PlannerAgent(provider=fake_provider)
        assert planner._provider is fake_provider
