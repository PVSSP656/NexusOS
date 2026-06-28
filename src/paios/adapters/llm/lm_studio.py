"""
adapters/llm/lm_studio.py — LM Studio LLM provider adapter.

This is the ONLY file in the codebase that imports from the openai package.
All other code interacts with the LLMProvider abstract interface.

LM Studio exposes an OpenAI-compatible API at localhost:1234/v1, so the
openai SDK works without modification. Changing the base_url is enough
to switch to the real OpenAI API, Ollama, or any compatible server.
"""

import time
from typing import Any

import httpx
from openai import AsyncOpenAI, APIConnectionError, APITimeoutError

from paios.core.ports.llm_provider import LLMProvider, LLMResponse, Message
from paios.observability.logger import get_logger, audit

log = get_logger(__name__)


class LMStudioProvider(LLMProvider):
    """
    Connects to LM Studio's local OpenAI-compatible API.

    Satisfies:
        FR-C-01 — connects to LM Studio local API
        FR-C-02 — swappable by changing config (base_url + model)
        FR-C-05 — logs every LLM call with tokens and latency
        FR-C-06 — graceful degradation when LM Studio is offline
    """

    def __init__(
        self,
        base_url: str,
        model: str,
        api_key: str = "lm-studio",
        timeout_seconds: int = 60,
        max_tokens: int = 2048,
        temperature: float = 0.7,
    ) -> None:
        self._model = model
        self._timeout = timeout_seconds
        self._default_max_tokens = max_tokens
        self._default_temperature = temperature

        # The openai AsyncClient — only lives here
        self._client = AsyncOpenAI(
            base_url=base_url,
            api_key=api_key,
            timeout=float(timeout_seconds),
            max_retries=0,  # We handle retries ourselves
        )

        log.info(
            "lm_studio_provider_init",
            base_url=base_url,
            model=model,
            timeout=timeout_seconds,
        )

    @property
    def model_name(self) -> str:
        return self._model

    async def complete(
        self,
        messages: list[Message],
        system: str = "",
        temperature: float | None = None,
        max_tokens: int | None = None,
        agent: str | None = None,
    ) -> LLMResponse:
        """
        Send messages to LM Studio and return a structured response.

        Args:
            messages:    Conversation turns (user/assistant pairs).
            system:      Optional system message prepended to the call.
            temperature: Per-call override; falls back to default.
            max_tokens:  Per-call override; falls back to default.
            agent:       Name of the calling agent (for audit logging).

        Returns:
            LLMResponse with content, token counts, and wall-clock latency.

        Raises:
            ConnectionError: If LM Studio is unreachable.
            TimeoutError:    If the model does not respond in time.
            RuntimeError:    For other API errors.
        """
        api_messages: list[dict[str, Any]] = []

        if system:
            api_messages.append({"role": "system", "content": system})

        api_messages.extend(m.to_dict() for m in messages)

        effective_temp = temperature if temperature is not None else self._default_temperature
        effective_max = max_tokens if max_tokens is not None else self._default_max_tokens

        log.debug(
            "llm_call_start",
            model=self._model,
            n_messages=len(api_messages),
            temperature=effective_temp,
            max_tokens=effective_max,
        )

        t0 = time.perf_counter()

        try:
            response = await self._client.chat.completions.create(
                model=self._model,
                messages=api_messages,  # type: ignore[arg-type]
                temperature=effective_temp,
                max_tokens=effective_max,
            )
        except APIConnectionError as exc:
            log.error("llm_connection_error", error=str(exc), model=self._model)
            raise ConnectionError(
                f"Cannot reach LM Studio at {self._client.base_url}. "
                "Is LM Studio running with a model loaded?"
            ) from exc
        except APITimeoutError as exc:
            log.error("llm_timeout", timeout=self._timeout, model=self._model)
            raise TimeoutError(
                f"LM Studio did not respond within {self._timeout}s. "
                "Try a smaller model or increase LLM_TIMEOUT_SECONDS."
            ) from exc
        except Exception as exc:
            log.error("llm_unexpected_error", error=str(exc), model=self._model)
            raise RuntimeError(f"LLM error: {exc}") from exc

        latency_ms = (time.perf_counter() - t0) * 1000

        choice = response.choices[0]
        content = choice.message.content or ""
        usage = response.usage

        result = LLMResponse(
            content=content,
            model=response.model or self._model,
            prompt_tokens=usage.prompt_tokens if usage else 0,
            completion_tokens=usage.completion_tokens if usage else 0,
            latency_ms=latency_ms,
        )

        # Audit log every call (FR-C-05)
        audit.llm_call(
            model=result.model,
            prompt_tokens=result.prompt_tokens,
            completion_tokens=result.completion_tokens,
            latency_ms=result.latency_ms,
            agent=agent,
        )

        log.debug(
            "llm_call_complete",
            model=result.model,
            prompt_tokens=result.prompt_tokens,
            completion_tokens=result.completion_tokens,
            latency_ms=round(latency_ms, 1),
        )

        return result

    async def health_check(self) -> bool:
        """
        Check if LM Studio is reachable by hitting the models endpoint.

        Returns True if reachable and models are loaded, False otherwise.
        Never raises.
        """
        try:
            async with httpx.AsyncClient(timeout=5.0) as client:
                # Derive base URL without the /v1 suffix for the models check
                base = str(self._client.base_url).rstrip("/")
                resp = await client.get(f"{base}/models")
                healthy = resp.status_code == 200
                if not healthy:
                    log.warning(
                        "health_check_failed",
                        status_code=resp.status_code,
                        url=base,
                    )
                return healthy
        except Exception as exc:
            log.warning("health_check_unreachable", error=str(exc))
            return False
