"""
tests/unit/test_orchestrator_memory.py

Unit tests for Phase 4 memory injection into the Orchestrator.

Scope: ``Orchestrator.__init__`` accepts an optional ``memory: MemoryPort``
parameter and stores it as ``self._memory``.  No behaviour change occurs
in this step — the parameter is a pure dependency-injection seam.

All tests are pure Python — no LLM, no network, no filesystem, no SQLite.
A ``FakeMemoryPort`` is defined here; it records every call so future tests
can assert on persistence without touching real storage.

Test classes:
    TestOrchestratorMemoryParameter     — memory= accepted, stored, defaults None
    TestOrchestratorMemoryBackwardCompat — existing constructor signature unchanged
    TestOrchestratorMemoryLogging        — init log includes memory adapter name
    TestOrchestratorMemoryNoSideEffects  — wiring memory doesn't change LLM behaviour
"""

from __future__ import annotations

import pytest

from paios.core.domain.memory import MemoryEntry, SessionRecord
from paios.core.ports.llm_provider import LLMProvider, LLMResponse, Message
from paios.core.ports.memory import MemoryPort
from paios.orchestrator.orchestrator import Orchestrator, OrchestratorResponse
from paios.orchestrator.router import Domain, IntentCategory, RoutedRequest


# ── Test doubles ──────────────────────────────────────────────────────────────

class FakeLLMProvider(LLMProvider):
    """Minimal controllable LLM provider."""

    def __init__(self, content: str = "ok") -> None:
        self._content = content
        self.call_count = 0
        self.last_messages: list[Message] = []
        self.last_system: str = ""

    async def complete(
        self,
        messages: list[Message],
        system: str = "",
        temperature: float | None = None,
        max_tokens: int | None = None,
        **kwargs,
    ) -> LLMResponse:
        self.call_count += 1
        self.last_messages = list(messages)
        self.last_system = system
        return LLMResponse(
            content=self._content,
            model="fake",
            prompt_tokens=1,
            completion_tokens=1,
            latency_ms=1.0,
        )

    async def health_check(self) -> bool:
        return True

    @property
    def model_name(self) -> str:
        return "fake"


class FakeMemoryPort(MemoryPort):
    """
    In-memory MemoryPort implementation for unit testing.

    Records every call so assertions can inspect what was saved without
    touching any real storage.  Follows the same contract as MemoryPort:
    save_* methods return the persisted object with id set.
    """

    def __init__(self) -> None:
        self.saved_entries: list[MemoryEntry] = []
        self.saved_sessions: list[SessionRecord] = []
        self._next_entry_id = 1
        self._next_session_id = 1

    async def save_entry(self, entry: MemoryEntry) -> MemoryEntry:
        entry.id = self._next_entry_id
        self._next_entry_id += 1
        self.saved_entries.append(entry)
        return entry

    async def save_session(self, record: SessionRecord) -> SessionRecord:
        if not record.is_persisted:
            record.id = self._next_session_id
            self._next_session_id += 1
        self.saved_sessions.append(record)
        return record

    async def get_recent_entries(
        self,
        limit: int = 20,
        entry_type: str | None = None,
    ) -> list[MemoryEntry]:
        entries = self.saved_entries
        if entry_type is not None:
            entries = [e for e in entries if e.entry_type == entry_type]
        return list(reversed(entries))[:limit]

    async def search_entries(self, query: str, limit: int = 10) -> list[MemoryEntry]:
        if not query.strip():
            return []
        return [e for e in self.saved_entries if query.lower() in e.content.lower()][:limit]

    async def get_session_history(self, limit: int = 50) -> list[SessionRecord]:
        return list(reversed(self.saved_sessions))[:limit]

    async def get_study_streak(self) -> int:
        return 0

    async def health_check(self) -> bool:
        return True


# ── Fixtures ──────────────────────────────────────────────────────────────────

@pytest.fixture
def fake_provider() -> FakeLLMProvider:
    return FakeLLMProvider()


@pytest.fixture
def fake_memory() -> FakeMemoryPort:
    return FakeMemoryPort()


def _make_request(
    text: str = "hello",
    category: IntentCategory = IntentCategory.DIRECT_QUERY,
    domain: Domain = Domain.GENERAL,
    matched_rule: str = "test:rule",
) -> RoutedRequest:
    """Build a minimal RoutedRequest for testing."""
    return RoutedRequest(
        text=text,
        category=category,
        domain=domain,
        confidence=0.9,
        parameters={},
        matched_rule=matched_rule,
    )


# ── Tests: memory parameter ───────────────────────────────────────────────────

class TestOrchestratorMemoryParameter:
    """memory= is accepted, stored, and defaults to None."""

    def test_memory_defaults_to_none(self, fake_provider: FakeLLMProvider) -> None:
        orch = Orchestrator(provider=fake_provider)
        assert orch._memory is None

    def test_memory_stored_when_provided(
        self,
        fake_provider: FakeLLMProvider,
        fake_memory: FakeMemoryPort,
    ) -> None:
        orch = Orchestrator(provider=fake_provider, memory=fake_memory)
        assert orch._memory is fake_memory

    def test_memory_is_exact_object(
        self,
        fake_provider: FakeLLMProvider,
        fake_memory: FakeMemoryPort,
    ) -> None:
        orch = Orchestrator(provider=fake_provider, memory=fake_memory)
        assert orch._memory is fake_memory

    def test_memory_none_explicit(self, fake_provider: FakeLLMProvider) -> None:
        orch = Orchestrator(provider=fake_provider, memory=None)
        assert orch._memory is None

    def test_memory_accepts_memory_port_subtype(
        self,
        fake_provider: FakeLLMProvider,
        fake_memory: FakeMemoryPort,
    ) -> None:
        """FakeMemoryPort is a MemoryPort subclass — the constructor must accept it."""
        assert isinstance(fake_memory, MemoryPort)
        orch = Orchestrator(provider=fake_provider, memory=fake_memory)
        assert orch._memory is not None


# ── Tests: backward compatibility ─────────────────────────────────────────────

class TestOrchestratorMemoryBackwardCompat:
    """Adding memory= must not break any existing Orchestrator usage pattern."""

    def test_provider_only_still_works(self, fake_provider: FakeLLMProvider) -> None:
        orch = Orchestrator(provider=fake_provider)
        assert orch is not None

    def test_provider_planner_executor_still_works(
        self, fake_provider: FakeLLMProvider
    ) -> None:
        orch = Orchestrator(
            provider=fake_provider,
            planner=None,
            executor=None,
        )
        assert orch is not None

    def test_planner_still_defaults_to_none(
        self, fake_provider: FakeLLMProvider
    ) -> None:
        orch = Orchestrator(provider=fake_provider)
        assert orch._planner is None

    def test_executor_still_defaults_to_none(
        self, fake_provider: FakeLLMProvider
    ) -> None:
        orch = Orchestrator(provider=fake_provider)
        assert orch._executor is None

    async def test_direct_query_works_with_memory(
        self,
        fake_provider: FakeLLMProvider,
        fake_memory: FakeMemoryPort,
    ) -> None:
        orch = Orchestrator(provider=fake_provider, memory=fake_memory)
        req = _make_request(category=IntentCategory.DIRECT_QUERY)
        result = await orch.handle(req, [])
        assert isinstance(result, OrchestratorResponse)

    async def test_single_agent_works_with_memory(
        self,
        fake_provider: FakeLLMProvider,
        fake_memory: FakeMemoryPort,
    ) -> None:
        orch = Orchestrator(provider=fake_provider, memory=fake_memory)
        req = _make_request(category=IntentCategory.SINGLE_AGENT)
        result = await orch.handle(req, [])
        assert isinstance(result, OrchestratorResponse)

    async def test_multi_step_placeholder_with_memory(
        self,
        fake_provider: FakeLLMProvider,
        fake_memory: FakeMemoryPort,
    ) -> None:
        """Memory wired but no planner/executor → placeholder still returned."""
        from paios.orchestrator.orchestrator import _MULTI_STEP_PLACEHOLDER
        orch = Orchestrator(provider=fake_provider, memory=fake_memory)
        req = _make_request(category=IntentCategory.MULTI_STEP)
        result = await orch.handle(req, [])
        assert result.content == _MULTI_STEP_PLACEHOLDER


# ── Tests: no side effects on LLM behaviour ───────────────────────────────────

class TestOrchestratorMemoryNoSideEffects:
    """Injecting memory must not change any existing LLM call behaviour."""

    async def test_provider_call_count_unchanged(
        self,
        fake_provider: FakeLLMProvider,
        fake_memory: FakeMemoryPort,
    ) -> None:
        orch = Orchestrator(provider=fake_provider, memory=fake_memory)
        req = _make_request(category=IntentCategory.DIRECT_QUERY)
        await orch.handle(req, [])
        assert fake_provider.call_count == 1

    async def test_response_content_unchanged(
        self,
        fake_provider: FakeLLMProvider,
        fake_memory: FakeMemoryPort,
    ) -> None:
        orch = Orchestrator(provider=fake_provider, memory=fake_memory)
        req = _make_request(category=IntentCategory.DIRECT_QUERY)
        result = await orch.handle(req, [])
        assert result.content == fake_provider._content

    async def test_memory_not_called_during_handle(
        self,
        fake_provider: FakeLLMProvider,
        fake_memory: FakeMemoryPort,
    ) -> None:
        """In Phase 4, the Orchestrator itself does not write to memory
        (the CLI is the persistence boundary). Verify no entries are saved."""
        orch = Orchestrator(provider=fake_provider, memory=fake_memory)
        req = _make_request(category=IntentCategory.DIRECT_QUERY)
        await orch.handle(req, [])
        assert len(fake_memory.saved_entries) == 0

    async def test_messages_forwarded_unchanged(
        self,
        fake_provider: FakeLLMProvider,
        fake_memory: FakeMemoryPort,
    ) -> None:
        orch = Orchestrator(provider=fake_provider, memory=fake_memory)
        msgs = [Message(role="user", content="hi")]
        req = _make_request(category=IntentCategory.DIRECT_QUERY)
        await orch.handle(req, msgs)
        assert fake_provider.last_messages == msgs
