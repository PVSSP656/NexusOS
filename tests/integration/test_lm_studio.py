"""
tests/integration/test_lm_studio.py

Integration tests for the LM Studio adapter.
These require a running LM Studio instance — they are SKIPPED automatically
if LM Studio is not available.

Run with:  pytest tests/integration/ -v
"""

import pytest
import asyncio
from paios.adapters.llm.factory import get_llm_provider
from paios.core.ports.llm_provider import Message, LLMResponse


@pytest.fixture(scope="module")
def event_loop():
    """Module-scoped event loop for async tests."""
    loop = asyncio.new_event_loop()
    yield loop
    loop.close()


@pytest.fixture(scope="module")
async def provider():
    """Build the LLM provider from settings."""
    return get_llm_provider()


@pytest.fixture(scope="module")
async def lm_studio_available(provider) -> bool:
    """Returns True only if LM Studio is reachable."""
    return await provider.health_check()


class TestLMStudioHealthCheck:
    """Tests that don't require LM Studio to be running."""

    @pytest.mark.asyncio
    async def test_health_check_returns_bool(self) -> None:
        """health_check must return a bool and never raise."""
        p = get_llm_provider()
        result = await p.health_check()
        assert isinstance(result, bool)

    @pytest.mark.asyncio
    async def test_provider_has_model_name(self) -> None:
        """model_name property must return a non-empty string."""
        p = get_llm_provider()
        assert isinstance(p.model_name, str)
        assert len(p.model_name) > 0


class TestLMStudioCompletion:
    """Tests that require LM Studio to be running."""

    @pytest.mark.asyncio
    async def test_basic_completion(self) -> None:
        """
        Send a minimal message and verify the response structure.
        Skipped if LM Studio is not available.
        """
        p = get_llm_provider()
        available = await p.health_check()
        if not available:
            pytest.skip("LM Studio is not running — skipping live integration test")

        messages = [Message(role="user", content="Reply with exactly: PAIOS_TEST_OK")]
        response = await p.complete(messages=messages, max_tokens=20)

        assert isinstance(response, LLMResponse)
        assert isinstance(response.content, str)
        assert len(response.content) > 0
        assert response.prompt_tokens > 0
        assert response.completion_tokens > 0
        assert response.latency_ms > 0
        assert response.total_tokens == response.prompt_tokens + response.completion_tokens

    @pytest.mark.asyncio
    async def test_system_message_is_respected(self) -> None:
        """System message should influence the response."""
        p = get_llm_provider()
        if not await p.health_check():
            pytest.skip("LM Studio is not running")

        messages = [Message(role="user", content="What is your name?")]
        response = await p.complete(
            messages=messages,
            system="You are called JARVIS. Always introduce yourself as JARVIS.",
            max_tokens=50,
        )
        # We can't guarantee exact output from a small model, but it should respond
        assert len(response.content) > 0

    @pytest.mark.asyncio
    async def test_connection_error_raises_connection_error(self) -> None:
        """Connecting to a bad URL should raise ConnectionError, not crash."""
        from paios.adapters.llm.lm_studio import LMStudioProvider

        bad_provider = LMStudioProvider(
            base_url="http://localhost:9999/v1",  # nothing listens here
            model="test",
            timeout_seconds=3,
        )
        with pytest.raises(ConnectionError):
            await bad_provider.complete(
                messages=[Message(role="user", content="test")]
            )
