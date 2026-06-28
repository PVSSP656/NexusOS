"""
adapters/llm/factory.py — LLM provider factory.

The only place in the codebase that decides which concrete LLMProvider
to instantiate. All other code calls get_llm_provider() and receives
the abstract interface.
"""

from paios.config.settings import get_settings
from paios.core.ports.llm_provider import LLMProvider


def get_llm_provider() -> LLMProvider:
    """
    Build and return the configured LLM provider.

    Currently only LM Studio is supported. Future providers (OpenAI,
    Ollama, Anthropic) will be added here with a match on a PROVIDER
    env var.

    Returns:
        A fully-configured LLMProvider instance.
    """
    # Import here to avoid circular imports and to keep the openai
    # dependency isolated to the adapters layer.
    from paios.adapters.llm.lm_studio import LMStudioProvider

    cfg = get_settings()

    return LMStudioProvider(
        base_url=cfg.llm.base_url,
        model=cfg.llm.model,
        api_key=cfg.llm.api_key,
        timeout_seconds=cfg.llm_behaviour.timeout_seconds,
        max_tokens=cfg.llm_behaviour.max_tokens,
        temperature=cfg.llm_behaviour.temperature,
    )
