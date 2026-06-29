"""
tests/unit/test_agent_registry.py

Unit tests for AgentRegistry (orchestrator/agent_registry.py).

All tests are pure Python — no LLM, no network, no filesystem.

Test structure:
    TestRegister      — register() stores agents correctly
    TestGet           — get() returns agent or None
    TestHas           — has() reflects registry state
    TestOverwrite     — last register() wins for same domain
    TestMultiDomain   — independent registrations don't interfere
"""

import pytest

from paios.core.domain.agent import AgentResponse
from paios.core.ports.agent import AgentPort
from paios.core.ports.llm_provider import Message
from paios.orchestrator.agent_registry import AgentRegistry
from paios.orchestrator.router import Domain


# ── Fake ──────────────────────────────────────────────────────────────────────

class FakeAgent(AgentPort):
    def __init__(self, name: str = "fake_agent") -> None:
        self._name = name

    @property
    def name(self) -> str:
        return self._name

    @property
    def description(self) -> str:
        return "A fake agent for testing."

    async def run(self, user_text: str, history: list[Message], system: str = "") -> AgentResponse:
        return AgentResponse(content="fake", agent_name=self._name, success=True)

    async def health_check(self) -> bool:
        return True


# ── 1. Register ───────────────────────────────────────────────────────────────

class TestRegister:
    def test_register_does_not_raise(self):
        registry = AgentRegistry()
        registry.register(Domain.GENERAL, FakeAgent())

    def test_registered_agent_is_retrievable(self):
        registry = AgentRegistry()
        agent = FakeAgent("general_agent")
        registry.register(Domain.GENERAL, agent)
        assert registry.get(Domain.GENERAL) is agent

    def test_register_returns_none(self):
        registry = AgentRegistry()
        result = registry.register(Domain.GENERAL, FakeAgent())
        assert result is None


# ── 2. Get ────────────────────────────────────────────────────────────────────

class TestGet:
    def test_get_returns_none_for_empty_registry(self):
        registry = AgentRegistry()
        assert registry.get(Domain.GENERAL) is None

    def test_get_returns_none_for_unregistered_domain(self):
        registry = AgentRegistry()
        registry.register(Domain.GENERAL, FakeAgent())
        assert registry.get(Domain.STUDY) is None

    def test_get_returns_correct_agent(self):
        registry = AgentRegistry()
        agent = FakeAgent("knowledge_agent")
        registry.register(Domain.KNOWLEDGE if hasattr(Domain, "KNOWLEDGE") else Domain.GENERAL, agent)
        domain = Domain.KNOWLEDGE if hasattr(Domain, "KNOWLEDGE") else Domain.GENERAL
        assert registry.get(domain) is agent

    def test_get_does_not_raise_for_any_domain(self):
        registry = AgentRegistry()
        for domain in Domain:
            assert registry.get(domain) is None  # no exception


# ── 3. Has ────────────────────────────────────────────────────────────────────

class TestHas:
    def test_has_false_for_empty_registry(self):
        registry = AgentRegistry()
        assert registry.has(Domain.GENERAL) is False

    def test_has_true_after_register(self):
        registry = AgentRegistry()
        registry.register(Domain.GENERAL, FakeAgent())
        assert registry.has(Domain.GENERAL) is True

    def test_has_false_for_different_domain(self):
        registry = AgentRegistry()
        registry.register(Domain.GENERAL, FakeAgent())
        assert registry.has(Domain.STUDY) is False

    def test_has_consistent_with_get(self):
        registry = AgentRegistry()
        registry.register(Domain.GENERAL, FakeAgent())
        for domain in Domain:
            assert registry.has(domain) == (registry.get(domain) is not None)


# ── 4. Overwrite ──────────────────────────────────────────────────────────────

class TestOverwrite:
    def test_second_register_replaces_first(self):
        registry = AgentRegistry()
        first = FakeAgent("first")
        second = FakeAgent("second")
        registry.register(Domain.GENERAL, first)
        registry.register(Domain.GENERAL, second)
        assert registry.get(Domain.GENERAL) is second

    def test_has_still_true_after_overwrite(self):
        registry = AgentRegistry()
        registry.register(Domain.GENERAL, FakeAgent("first"))
        registry.register(Domain.GENERAL, FakeAgent("second"))
        assert registry.has(Domain.GENERAL) is True


# ── 5. Multi-domain ───────────────────────────────────────────────────────────

class TestMultiDomain:
    def test_independent_registrations(self):
        registry = AgentRegistry()
        a1 = FakeAgent("study_agent")
        a2 = FakeAgent("general_agent")
        registry.register(Domain.STUDY, a1)
        registry.register(Domain.GENERAL, a2)
        assert registry.get(Domain.STUDY) is a1
        assert registry.get(Domain.GENERAL) is a2

    def test_registrations_do_not_interfere(self):
        registry = AgentRegistry()
        registry.register(Domain.STUDY, FakeAgent("study"))
        assert registry.get(Domain.GENERAL) is None
        assert registry.has(Domain.GENERAL) is False

    def test_all_domains_can_be_registered(self):
        registry = AgentRegistry()
        agents = {domain: FakeAgent(domain.value) for domain in Domain}
        for domain, agent in agents.items():
            registry.register(domain, agent)
        for domain, agent in agents.items():
            assert registry.get(domain) is agent
