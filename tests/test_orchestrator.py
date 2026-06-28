"""
tests/unit/test_orchestrator.py

Unit tests for the Orchestrator (Module 2.2).

All tests are pure Python — no LLM, no network, no filesystem.
A FakeLLMProvider is injected in every test so the orchestrator's
routing and response-building logic is exercised in total isolation.

Test structure:
    TestOrchestratorResponseContract  — shape of OrchestratorResponse
    TestRoutingToLLM                  — DIRECT / SINGLE_AGENT → provider
    TestMultiStepPlaceholder          — MULTI_STEP → no LLM, placeholder text
    TestProviderCallArguments         — messages and system are forwarded correctly
    TestLLMMetadataPropagation        — tokens, latency, model flow through
    TestErrorPropagation              — provider exceptions propagate unchanged
    TestDependencyInjection           — different providers, same interface
    TestUsedLlmProperty               — OrchestratorResponse.used_llm
    TestAllCategories                 — handle() covers every IntentCategory value
"""

import pytest

from paios.core.ports.llm_provider import LLMProvider, LLMResponse, Message
from paios.orchestrator.orchestrator import (
    Orchestrator,
    OrchestratorResponse,
    _MULTI_STEP_PLACEHOLDER,
)
from paios.orchestrator.router import Domain, IntentCategory, RoutedRequest


# ── Helpers ───────────────────────────────────────────────────────────────────

class FakeLLMProvider(LLMProvider):
    """
    Controllable test double for LLMProvider.

    - Records every call so tests can assert call count and arguments.
    - Returns a configurable LLMResponse (or raises a configurable exception).
    """

    def __init__(
        self,
        content: str = "fake response",
        model: str = "fake-model",
        prompt_tokens: int = 10,
        completion_tokens: int = 5,
        latency_ms: float = 42.0,
        raises: Exception | None = None,
    ) -> None:
        self.call_count = 0
        self.last_messages: list[Message] = []
        self.last_system: str = ""
        self._content = content
        self._model = model
        self._prompt_tokens = prompt_tokens
        self._completion_tokens = completion_tokens
        self._latency_ms = latency_ms
        self._raises = raises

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
        return True

    @property
    def model_name(self) -> str:
        return self._model


def _make_request(
    text: str = "test input",
    category: IntentCategory = IntentCategory.SINGLE_AGENT,
    domain: Domain = Domain.GENERAL,
    matched_rule: str = "single:general_fallback",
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


def _make_messages(*texts: str) -> list[Message]:
    """Build a list of alternating user/assistant Messages."""
    messages = []
    for i, text in enumerate(texts):
        role = "user" if i % 2 == 0 else "assistant"
        messages.append(Message(role=role, content=text))
    return messages


# ── Fixtures ──────────────────────────────────────────────────────────────────

@pytest.fixture
def fake_provider() -> FakeLLMProvider:
    return FakeLLMProvider()


@pytest.fixture
def orchestrator(fake_provider: FakeLLMProvider) -> Orchestrator:
    return Orchestrator(provider=fake_provider)


# ── OrchestratorResponse contract ─────────────────────────────────────────────

class TestOrchestratorResponseContract:
    """The OrchestratorResponse shape must never change without a migration plan."""

    async def test_handle_returns_orchestrator_response(
        self, orchestrator: Orchestrator
    ) -> None:
        result = await orchestrator.handle(_make_request(), [])
        assert isinstance(result, OrchestratorResponse)

    async def test_content_is_always_a_string(
        self, orchestrator: Orchestrator
    ) -> None:
        result = await orchestrator.handle(_make_request(), [])
        assert isinstance(result.content, str)

    async def test_content_is_never_empty_for_llm_path(
        self, orchestrator: Orchestrator
    ) -> None:
        result = await orchestrator.handle(_make_request(), [])
        assert result.content != ""

    async def test_category_matches_request(
        self, orchestrator: Orchestrator
    ) -> None:
        for cat in [IntentCategory.DIRECT_QUERY, IntentCategory.SINGLE_AGENT]:
            req = _make_request(category=cat)
            result = await orchestrator.handle(req, [])
            assert result.category is cat

    async def test_domain_matches_request(
        self, orchestrator: Orchestrator
    ) -> None:
        for dom in Domain:
            req = _make_request(category=IntentCategory.SINGLE_AGENT, domain=dom)
            result = await orchestrator.handle(req, [])
            assert result.domain is dom

    async def test_routed_by_matches_matched_rule(
        self, orchestrator: Orchestrator
    ) -> None:
        req = _make_request(matched_rule="direct:streak")
        result = await orchestrator.handle(req, [])
        assert result.routed_by == "direct:streak"

    async def test_multi_step_category_on_placeholder(
        self, orchestrator: Orchestrator
    ) -> None:
        req = _make_request(category=IntentCategory.MULTI_STEP)
        result = await orchestrator.handle(req, [])
        assert result.category is IntentCategory.MULTI_STEP


# ── Routing: DIRECT_QUERY and SINGLE_AGENT call the provider ─────────────────

class TestRoutingToLLM:
    """DIRECT_QUERY and SINGLE_AGENT must both reach the LLM provider."""

    async def test_direct_query_calls_provider(
        self, orchestrator: Orchestrator, fake_provider: FakeLLMProvider
    ) -> None:
        req = _make_request(category=IntentCategory.DIRECT_QUERY)
        await orchestrator.handle(req, [])
        assert fake_provider.call_count == 1

    async def test_single_agent_calls_provider(
        self, orchestrator: Orchestrator, fake_provider: FakeLLMProvider
    ) -> None:
        req = _make_request(category=IntentCategory.SINGLE_AGENT)
        await orchestrator.handle(req, [])
        assert fake_provider.call_count == 1

    async def test_direct_query_content_comes_from_provider(
        self, fake_provider: FakeLLMProvider
    ) -> None:
        fake_provider._content = "direct answer"
        orch = Orchestrator(provider=fake_provider)
        req = _make_request(category=IntentCategory.DIRECT_QUERY)
        result = await orch.handle(req, [])
        assert result.content == "direct answer"

    async def test_single_agent_content_comes_from_provider(
        self, fake_provider: FakeLLMProvider
    ) -> None:
        fake_provider._content = "agent answer"
        orch = Orchestrator(provider=fake_provider)
        req = _make_request(category=IntentCategory.SINGLE_AGENT)
        result = await orch.handle(req, [])
        assert result.content == "agent answer"

    async def test_each_call_invokes_provider_exactly_once(
        self, orchestrator: Orchestrator, fake_provider: FakeLLMProvider
    ) -> None:
        req = _make_request(category=IntentCategory.SINGLE_AGENT)
        await orchestrator.handle(req, [])
        await orchestrator.handle(req, [])
        assert fake_provider.call_count == 2


# ── MULTI_STEP: placeholder, no LLM call ──────────────────────────────────────

class TestMultiStepPlaceholder:
    """MULTI_STEP must return the placeholder without touching the provider."""

    async def test_multi_step_does_not_call_provider(
        self, orchestrator: Orchestrator, fake_provider: FakeLLMProvider
    ) -> None:
        req = _make_request(category=IntentCategory.MULTI_STEP)
        await orchestrator.handle(req, [])
        assert fake_provider.call_count == 0

    async def test_multi_step_returns_placeholder_text(
        self, orchestrator: Orchestrator
    ) -> None:
        req = _make_request(category=IntentCategory.MULTI_STEP)
        result = await orchestrator.handle(req, [])
        assert result.content == _MULTI_STEP_PLACEHOLDER

    async def test_multi_step_content_mentions_not_implemented(
        self, orchestrator: Orchestrator
    ) -> None:
        req = _make_request(category=IntentCategory.MULTI_STEP)
        result = await orchestrator.handle(req, [])
        assert "not implemented" in result.content.lower()

    async def test_multi_step_model_is_none(
        self, orchestrator: Orchestrator
    ) -> None:
        req = _make_request(category=IntentCategory.MULTI_STEP)
        result = await orchestrator.handle(req, [])
        assert result.model is None

    async def test_multi_step_total_tokens_is_none(
        self, orchestrator: Orchestrator
    ) -> None:
        req = _make_request(category=IntentCategory.MULTI_STEP)
        result = await orchestrator.handle(req, [])
        assert result.total_tokens is None

    async def test_multi_step_latency_is_none(
        self, orchestrator: Orchestrator
    ) -> None:
        req = _make_request(category=IntentCategory.MULTI_STEP)
        result = await orchestrator.handle(req, [])
        assert result.latency_ms is None


# ── Provider call arguments ───────────────────────────────────────────────────

class TestProviderCallArguments:
    """Messages and system prompt must be forwarded to the provider unchanged."""

    async def test_messages_are_forwarded(
        self, orchestrator: Orchestrator, fake_provider: FakeLLMProvider
    ) -> None:
        msgs = _make_messages("hello", "hi", "what is eigenvalue?")
        await orchestrator.handle(_make_request(), msgs)
        assert fake_provider.last_messages == msgs

    async def test_empty_messages_are_forwarded(
        self, orchestrator: Orchestrator, fake_provider: FakeLLMProvider
    ) -> None:
        await orchestrator.handle(_make_request(), [])
        assert fake_provider.last_messages == []

    async def test_system_prompt_is_forwarded(
        self, orchestrator: Orchestrator, fake_provider: FakeLLMProvider
    ) -> None:
        await orchestrator.handle(_make_request(), [], system="You are PAIOS.")
        assert fake_provider.last_system == "You are PAIOS."

    async def test_empty_system_prompt_is_forwarded(
        self, orchestrator: Orchestrator, fake_provider: FakeLLMProvider
    ) -> None:
        await orchestrator.handle(_make_request(), [], system="")
        assert fake_provider.last_system == ""

    async def test_system_defaults_to_empty_string(
        self, orchestrator: Orchestrator, fake_provider: FakeLLMProvider
    ) -> None:
        # Call without the system keyword argument
        await orchestrator.handle(_make_request(), [])
        assert fake_provider.last_system == ""

    async def test_messages_not_mutated_by_orchestrator(
        self, orchestrator: Orchestrator
    ) -> None:
        msgs = _make_messages("original message")
        original_text = msgs[0].content
        await orchestrator.handle(_make_request(), msgs)
        assert msgs[0].content == original_text


# ── LLM metadata propagation ─────────────────────────────────────────────────

class TestLLMMetadataPropagation:
    """Token counts, latency, and model name must flow through unchanged."""

    async def test_model_is_propagated(self) -> None:
        provider = FakeLLMProvider(model="qwen2.5-0.5b")
        result = await Orchestrator(provider).handle(_make_request(), [])
        assert result.model == "qwen2.5-0.5b"

    async def test_total_tokens_is_propagated(self) -> None:
        provider = FakeLLMProvider(prompt_tokens=20, completion_tokens=8)
        result = await Orchestrator(provider).handle(_make_request(), [])
        assert result.total_tokens == 28

    async def test_latency_ms_is_propagated(self) -> None:
        provider = FakeLLMProvider(latency_ms=123.45)
        result = await Orchestrator(provider).handle(_make_request(), [])
        assert result.latency_ms == pytest.approx(123.45)

    async def test_zero_tokens_are_propagated(self) -> None:
        provider = FakeLLMProvider(prompt_tokens=0, completion_tokens=0)
        result = await Orchestrator(provider).handle(_make_request(), [])
        assert result.total_tokens == 0


# ── Error propagation ─────────────────────────────────────────────────────────

class TestErrorPropagation:
    """Provider exceptions must propagate to the caller unchanged."""

    async def test_connection_error_propagates(self) -> None:
        provider = FakeLLMProvider(raises=ConnectionError("LM Studio offline"))
        orch = Orchestrator(provider=provider)
        with pytest.raises(ConnectionError, match="LM Studio offline"):
            await orch.handle(_make_request(), [])

    async def test_timeout_error_propagates(self) -> None:
        provider = FakeLLMProvider(raises=TimeoutError("60s timeout"))
        orch = Orchestrator(provider=provider)
        with pytest.raises(TimeoutError):
            await orch.handle(_make_request(), [])

    async def test_runtime_error_propagates(self) -> None:
        provider = FakeLLMProvider(raises=RuntimeError("unexpected"))
        orch = Orchestrator(provider=provider)
        with pytest.raises(RuntimeError):
            await orch.handle(_make_request(), [])

    async def test_multi_step_never_raises_from_provider(
        self, orchestrator: Orchestrator
    ) -> None:
        """MULTI_STEP skips the provider entirely — errors cannot come from it."""
        req = _make_request(category=IntentCategory.MULTI_STEP)
        # Should not raise even though the fixture provider would raise if called
        result = await orchestrator.handle(req, [])
        assert result.content == _MULTI_STEP_PLACEHOLDER


# ── Dependency injection ──────────────────────────────────────────────────────

class TestDependencyInjection:
    """Different providers injected at construction must behave independently."""

    async def test_two_orchestrators_use_their_own_provider(self) -> None:
        p1 = FakeLLMProvider(content="from p1")
        p2 = FakeLLMProvider(content="from p2")
        o1 = Orchestrator(provider=p1)
        o2 = Orchestrator(provider=p2)
        req = _make_request()
        r1 = await o1.handle(req, [])
        r2 = await o2.handle(req, [])
        assert r1.content == "from p1"
        assert r2.content == "from p2"
        assert p1.call_count == 1
        assert p2.call_count == 1

    async def test_replacing_provider_changes_response(self) -> None:
        req = _make_request()
        fast = FakeLLMProvider(content="fast answer", latency_ms=10.0)
        slow = FakeLLMProvider(content="slow answer", latency_ms=5000.0)
        r_fast = await Orchestrator(fast).handle(req, [])
        r_slow = await Orchestrator(slow).handle(req, [])
        assert r_fast.content != r_slow.content


# ── used_llm property ────────────────────────────────────────────────────────

class TestUsedLlmProperty:
    """OrchestratorResponse.used_llm must correctly reflect LLM usage."""

    async def test_direct_query_used_llm_is_true(
        self, orchestrator: Orchestrator
    ) -> None:
        req = _make_request(category=IntentCategory.DIRECT_QUERY)
        result = await orchestrator.handle(req, [])
        assert result.used_llm is True

    async def test_single_agent_used_llm_is_true(
        self, orchestrator: Orchestrator
    ) -> None:
        req = _make_request(category=IntentCategory.SINGLE_AGENT)
        result = await orchestrator.handle(req, [])
        assert result.used_llm is True

    async def test_multi_step_used_llm_is_false(
        self, orchestrator: Orchestrator
    ) -> None:
        req = _make_request(category=IntentCategory.MULTI_STEP)
        result = await orchestrator.handle(req, [])
        assert result.used_llm is False


# ── Full coverage of all IntentCategory values ───────────────────────────────

class TestAllCategories:
    """handle() must return a valid OrchestratorResponse for every category."""

    @pytest.mark.parametrize("category", list(IntentCategory))
    async def test_all_categories_return_response(
        self, orchestrator: Orchestrator, category: IntentCategory
    ) -> None:
        req = _make_request(category=category)
        result = await orchestrator.handle(req, [])
        assert isinstance(result, OrchestratorResponse)
        assert isinstance(result.content, str)
        assert result.content != ""

    @pytest.mark.parametrize("category", list(IntentCategory))
    async def test_all_categories_preserve_domain(
        self, orchestrator: Orchestrator, category: IntentCategory
    ) -> None:
        req = _make_request(category=category, domain=Domain.STUDY)
        result = await orchestrator.handle(req, [])
        assert result.domain is Domain.STUDY
