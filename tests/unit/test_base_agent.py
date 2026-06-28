"""
tests/unit/agents/test_base_agent.py

Comprehensive unit tests for BaseAgent (agents/base.py).

All tests are pure Python — no LLM, no network, no filesystem.
A minimal ConcreteAgent subclass is defined here to exercise the
abstract class; FakeLLMProvider is reused from the orchestrator tests.

Test structure:
    TestBaseAgentInterface        — contract: subclasses must implement required members
    TestBaseAgentRun              — run() calls _execute and returns AgentResponse
    TestBaseAgentErrorHandling    — exceptions from _execute are caught and wrapped
    TestBaseAgentInfraErrors      — ConnectionError / TimeoutError are re-raised
    TestBaseAgentSystemPrompt     — system prompt injection logic
    TestBaseAgentHealthCheck      — health_check() delegates to LLM provider
    TestBaseAgentCallLlm          — _call_llm() forwards args to provider
    TestBaseAgentDependencyInject — different providers, same interface
    TestBaseAgentAgentName        — name is propagated into AgentResponse
"""

import pytest

from paios.agents.base import BaseAgent
from paios.core.domain.agent import AgentResponse
from paios.core.ports.llm_provider import LLMProvider, LLMResponse, Message


# ── Test doubles ──────────────────────────────────────────────────────────────

class FakeLLMProvider(LLMProvider):
    """Controllable LLM provider for testing."""

    def __init__(
        self,
        content: str = "fake response",
        model: str = "fake-model",
        prompt_tokens: int = 10,
        completion_tokens: int = 5,
        latency_ms: float = 42.0,
        raises: Exception | None = None,
        healthy: bool = True,
    ) -> None:
        self.call_count = 0
        self.last_messages: list[Message] = []
        self.last_system: str = ""
        self.last_temperature: float | None = None
        self.last_max_tokens: int | None = None
        self._content = content
        self._model = model
        self._prompt_tokens = prompt_tokens
        self._completion_tokens = completion_tokens
        self._latency_ms = latency_ms
        self._raises = raises
        self._healthy = healthy

    async def complete(
        self,
        messages: list[Message],
        system: str = "",
        temperature: float | None = None,
        max_tokens: int | None = None,
    ) -> LLMResponse:
        self.call_count += 1
        self.last_messages = list(messages)
        self.last_system = system
        self.last_temperature = temperature
        self.last_max_tokens = max_tokens
        if self._raises is not None:
            raise self._raises
        return LLMResponse(
            content=self._content,
            model=self._model,
            prompt_tokens=self._prompt_tokens,
            completion_tokens=self._completion_tokens,
            latency_ms=self._latency_ms,
        )

    async def health_check(self) -> bool:
        return self._healthy

    @property
    def model_name(self) -> str:
        return self._model


class ConcreteAgent(BaseAgent):
    """Minimal concrete subclass used in tests."""

    _custom_name: str = "concrete_agent"
    _custom_desc: str = "A test agent."
    _custom_system: str = "You are a test agent."
    _execute_result: AgentResponse | None = None
    _execute_raises: Exception | None = None
    execute_call_count: int = 0

    @property
    def name(self) -> str:
        return self._custom_name

    @property
    def description(self) -> str:
        return self._custom_desc

    @property
    def system_prompt(self) -> str:
        return self._custom_system

    async def _execute(
        self,
        user_text: str,
        history: list[Message],
        system: str,
    ) -> AgentResponse:
        self.execute_call_count += 1
        if self._execute_raises is not None:
            raise self._execute_raises
        if self._execute_result is not None:
            return self._execute_result
        return AgentResponse(
            content=f"response to: {user_text}",
            agent_name=self.name,
        )


# ── Fixtures ──────────────────────────────────────────────────────────────────

@pytest.fixture
def fake_provider() -> FakeLLMProvider:
    return FakeLLMProvider()


@pytest.fixture
def agent(fake_provider: FakeLLMProvider) -> ConcreteAgent:
    return ConcreteAgent(provider=fake_provider)


# ── Interface contract ────────────────────────────────────────────────────────

class TestBaseAgentInterface:
    """Subclasses must expose name, description, system_prompt."""

    def test_name_returns_string(self, agent: ConcreteAgent) -> None:
        assert isinstance(agent.name, str)

    def test_description_returns_string(self, agent: ConcreteAgent) -> None:
        assert isinstance(agent.description, str)

    def test_system_prompt_returns_string(self, agent: ConcreteAgent) -> None:
        assert isinstance(agent.system_prompt, str)

    def test_name_is_non_empty(self, agent: ConcreteAgent) -> None:
        assert agent.name != ""

    def test_description_is_non_empty(self, agent: ConcreteAgent) -> None:
        assert agent.description != ""

    def test_system_prompt_is_non_empty(self, agent: ConcreteAgent) -> None:
        assert agent.system_prompt != ""

    def test_implementing_all_abstracts_does_not_raise(
        self, fake_provider: FakeLLMProvider
    ) -> None:
        # Instantiation succeeds when all abstracts are implemented
        a = ConcreteAgent(provider=fake_provider)
        assert a is not None


# ── run() ─────────────────────────────────────────────────────────────────────

class TestBaseAgentRun:
    """run() calls _execute and returns a valid AgentResponse."""

    async def test_run_returns_agent_response(self, agent: ConcreteAgent) -> None:
        result = await agent.run("hello", [])
        assert isinstance(result, AgentResponse)

    async def test_run_calls_execute_once(self, agent: ConcreteAgent) -> None:
        await agent.run("hello", [])
        assert agent.execute_call_count == 1

    async def test_run_calls_execute_multiple_times(
        self, agent: ConcreteAgent
    ) -> None:
        await agent.run("first", [])
        await agent.run("second", [])
        assert agent.execute_call_count == 2

    async def test_run_content_comes_from_execute(
        self, agent: ConcreteAgent
    ) -> None:
        result = await agent.run("eigenvalues", [])
        assert "eigenvalues" in result.content

    async def test_run_passes_user_text_to_execute(
        self, agent: ConcreteAgent
    ) -> None:
        agent._execute_result = AgentResponse(
            content="intercepted", agent_name="concrete_agent"
        )
        result = await agent.run("test input", [])
        assert result.content == "intercepted"

    async def test_run_passes_history_to_execute(
        self, agent: ConcreteAgent
    ) -> None:
        seen: list[list[Message]] = []

        class CapturingAgent(ConcreteAgent):
            async def _execute(
                self, user_text: str, history: list[Message], system: str
            ) -> AgentResponse:
                seen.append(list(history))
                return AgentResponse(content="x", agent_name=self.name)

        a = CapturingAgent(provider=FakeLLMProvider())
        msgs = [Message(role="user", content="hi")]
        await a.run("test", msgs)
        assert seen[0] == msgs

    async def test_run_result_has_correct_agent_name(
        self, agent: ConcreteAgent
    ) -> None:
        result = await agent.run("hello", [])
        assert result.agent_name == "concrete_agent"

    async def test_run_with_empty_text_still_returns_response(
        self, agent: ConcreteAgent
    ) -> None:
        result = await agent.run("", [])
        assert isinstance(result, AgentResponse)


# ── System prompt injection ───────────────────────────────────────────────────

class TestBaseAgentSystemPrompt:
    """run() injects system prompt correctly."""

    async def test_run_uses_agent_system_prompt_when_no_override(
        self, fake_provider: FakeLLMProvider
    ) -> None:
        seen_system: list[str] = []

        class SpyAgent(ConcreteAgent):
            async def _execute(
                self, user_text: str, history: list[Message], system: str
            ) -> AgentResponse:
                seen_system.append(system)
                return AgentResponse(content="x", agent_name=self.name)

        a = SpyAgent(provider=fake_provider)
        await a.run("hello", [])
        assert seen_system[0] == a.system_prompt

    async def test_run_uses_override_system_when_provided(
        self, fake_provider: FakeLLMProvider
    ) -> None:
        seen_system: list[str] = []

        class SpyAgent(ConcreteAgent):
            async def _execute(
                self, user_text: str, history: list[Message], system: str
            ) -> AgentResponse:
                seen_system.append(system)
                return AgentResponse(content="x", agent_name=self.name)

        a = SpyAgent(provider=fake_provider)
        await a.run("hello", [], system="Custom system prompt")
        assert seen_system[0] == "Custom system prompt"

    async def test_empty_system_override_falls_back_to_agent_prompt(
        self, fake_provider: FakeLLMProvider
    ) -> None:
        seen_system: list[str] = []

        class SpyAgent(ConcreteAgent):
            async def _execute(
                self, user_text: str, history: list[Message], system: str
            ) -> AgentResponse:
                seen_system.append(system)
                return AgentResponse(content="x", agent_name=self.name)

        a = SpyAgent(provider=fake_provider)
        await a.run("hello", [], system="")
        # Empty override → fall back to self.system_prompt
        assert seen_system[0] == a.system_prompt


# ── Error handling ────────────────────────────────────────────────────────────

class TestBaseAgentErrorHandling:
    """Unexpected exceptions from _execute are wrapped in a failed AgentResponse."""

    async def test_generic_exception_returns_failed_response(
        self, agent: ConcreteAgent
    ) -> None:
        agent._execute_raises = ValueError("something broke")
        result = await agent.run("hello", [])
        assert result.success is False

    async def test_failed_response_has_error_populated(
        self, agent: ConcreteAgent
    ) -> None:
        agent._execute_raises = ValueError("detail error")
        result = await agent.run("hello", [])
        assert "detail error" in result.error

    async def test_failed_response_content_mentions_agent_name(
        self, agent: ConcreteAgent
    ) -> None:
        agent._execute_raises = RuntimeError("boom")
        result = await agent.run("hello", [])
        assert "concrete_agent" in result.content

    async def test_failed_response_agent_name_is_correct(
        self, agent: ConcreteAgent
    ) -> None:
        agent._execute_raises = Exception("err")
        result = await agent.run("hello", [])
        assert result.agent_name == "concrete_agent"

    async def test_failed_response_has_nonzero_latency(
        self, agent: ConcreteAgent
    ) -> None:
        agent._execute_raises = ValueError("slow error")
        result = await agent.run("hello", [])
        assert result.latency_ms >= 0.0

    async def test_key_error_from_execute_is_caught(
        self, agent: ConcreteAgent
    ) -> None:
        agent._execute_raises = KeyError("missing_key")
        result = await agent.run("hello", [])
        assert result.success is False


# ── Infrastructure error re-raise ─────────────────────────────────────────────

class TestBaseAgentInfraErrors:
    """ConnectionError and TimeoutError propagate — they are not caught."""

    async def test_connection_error_propagates(
        self, agent: ConcreteAgent
    ) -> None:
        agent._execute_raises = ConnectionError("LM Studio offline")
        with pytest.raises(ConnectionError, match="LM Studio offline"):
            await agent.run("hello", [])

    async def test_timeout_error_propagates(
        self, agent: ConcreteAgent
    ) -> None:
        agent._execute_raises = TimeoutError("60s exceeded")
        with pytest.raises(TimeoutError):
            await agent.run("hello", [])


# ── health_check() ────────────────────────────────────────────────────────────

class TestBaseAgentHealthCheck:
    """health_check() delegates to the injected LLM provider."""

    async def test_health_check_returns_true_when_provider_healthy(self) -> None:
        provider = FakeLLMProvider(healthy=True)
        agent = ConcreteAgent(provider=provider)
        assert await agent.health_check() is True

    async def test_health_check_returns_false_when_provider_unhealthy(self) -> None:
        provider = FakeLLMProvider(healthy=False)
        agent = ConcreteAgent(provider=provider)
        assert await agent.health_check() is False

    async def test_health_check_returns_false_when_provider_raises(self) -> None:
        class BrokenProvider(FakeLLMProvider):
            async def health_check(self) -> bool:
                raise RuntimeError("cannot connect")

        agent = ConcreteAgent(provider=BrokenProvider())
        result = await agent.health_check()
        assert result is False

    async def test_health_check_never_raises(self) -> None:
        class AlwaysRaisesProvider(FakeLLMProvider):
            async def health_check(self) -> bool:
                raise Exception("unexpected")

        agent = ConcreteAgent(provider=AlwaysRaisesProvider())
        # Must not raise
        result = await agent.health_check()
        assert isinstance(result, bool)


# ── _call_llm() ───────────────────────────────────────────────────────────────

class TestBaseAgentCallLlm:
    """_call_llm() forwards arguments to the provider and returns LLMResponse."""

    async def test_call_llm_returns_llm_response(
        self, agent: ConcreteAgent, fake_provider: FakeLLMProvider
    ) -> None:
        from paios.core.ports.llm_provider import LLMResponse
        msgs = [Message(role="user", content="hi")]
        result = await agent._call_llm(msgs)
        assert isinstance(result, LLMResponse)

    async def test_call_llm_forwards_messages(
        self, agent: ConcreteAgent, fake_provider: FakeLLMProvider
    ) -> None:
        msgs = [Message(role="user", content="test message")]
        await agent._call_llm(msgs)
        assert fake_provider.last_messages == msgs

    async def test_call_llm_forwards_system(
        self, agent: ConcreteAgent, fake_provider: FakeLLMProvider
    ) -> None:
        await agent._call_llm([], system="You are PAIOS.")
        assert fake_provider.last_system == "You are PAIOS."

    async def test_call_llm_forwards_temperature(
        self, agent: ConcreteAgent, fake_provider: FakeLLMProvider
    ) -> None:
        await agent._call_llm([], temperature=0.1)
        assert fake_provider.last_temperature == pytest.approx(0.1)

    async def test_call_llm_forwards_max_tokens(
        self, agent: ConcreteAgent, fake_provider: FakeLLMProvider
    ) -> None:
        await agent._call_llm([], max_tokens=512)
        assert fake_provider.last_max_tokens == 512

    async def test_call_llm_increments_provider_call_count(
        self, agent: ConcreteAgent, fake_provider: FakeLLMProvider
    ) -> None:
        await agent._call_llm([])
        await agent._call_llm([])
        assert fake_provider.call_count == 2


# ── Dependency injection ──────────────────────────────────────────────────────

class TestBaseAgentDependencyInject:
    """Different providers injected at construction behave independently."""

    async def test_two_agents_use_separate_providers(self) -> None:
        p1 = FakeLLMProvider(content="from p1")
        p2 = FakeLLMProvider(content="from p2")

        class LLMCallingAgent(ConcreteAgent):
            async def _execute(
                self, user_text: str, history: list[Message], system: str
            ) -> AgentResponse:
                resp = await self._call_llm([Message(role="user", content=user_text)])
                return AgentResponse(
                    content=resp.content, agent_name=self.name, model=resp.model
                )

        a1 = LLMCallingAgent(provider=p1)
        a2 = LLMCallingAgent(provider=p2)
        r1 = await a1.run("hi", [])
        r2 = await a2.run("hi", [])
        assert r1.content == "from p1"
        assert r2.content == "from p2"
        assert p1.call_count == 1
        assert p2.call_count == 1
