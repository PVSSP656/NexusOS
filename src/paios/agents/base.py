"""
agents/base.py — BaseAgent abstract class.

All PAIOS specialist agents inherit from BaseAgent. It provides:
    - Enforced implementation of AgentPort
    - A built-in system prompt property that subclasses override
    - Structured logging with agent name and correlation IDs
    - Audit logging for every agent invocation
    - A consistent error-handling wrapper so subclasses only implement
      the happy path (_execute) and BaseAgent handles failure capture

Architecture note:
    BaseAgent depends only on:
        - paios.core.ports.agent      (AgentPort interface)
        - paios.core.ports.llm_provider (LLMProvider interface + types)
        - paios.core.ports.memory     (MemoryPort interface — optional)
        - paios.core.domain.agent     (AgentResponse)
        - paios.observability.logger  (logging infrastructure)

    No concrete adapter imports are allowed here. The LLMProvider and
    optional MemoryPort are injected at construction time.

Subclassing contract:
    class MyAgent(BaseAgent):
        @property
        def name(self) -> str: return "my_agent"

        @property
        def description(self) -> str: return "Does one specific thing."

        @property
        def system_prompt(self) -> str: return "You are a specialist in..."

        async def _execute(
            self,
            user_text: str,
            history: list[Message],
            system: str,
        ) -> AgentResponse:
            ...  # happy path only; errors are caught by BaseAgent.run()
"""

from __future__ import annotations

import time
from abc import abstractmethod

from paios.core.domain.agent import AgentResponse
from paios.core.ports.agent import AgentPort
from paios.core.ports.llm_provider import LLMProvider, LLMResponse, Message
from paios.core.ports.memory import MemoryPort
from paios.observability.logger import audit, get_logger, get_correlation_id

log = get_logger(__name__)


class BaseAgent(AgentPort):
    """
    Concrete base for all PAIOS agents.

    Subclasses implement three abstract properties (name, description,
    system_prompt) and one async method (_execute). Everything else —
    logging, error handling, audit trails — is handled here.

    Dependency injection:
        The LLMProvider is required at construction time. The MemoryPort
        is optional — subclasses that need persistent memory receive it
        here; those that do not are unaffected.
        Inject fakes in unit tests; inject real adapters in production.
    """

    def __init__(
        self,
        provider: LLMProvider,
        memory: MemoryPort | None = None,
    ) -> None:
        """
        Args:
            provider: The LLM backend this agent will call. Injected.
            memory:   Optional MemoryPort. When provided, subclasses can
                      call ``self._memory`` to read or write persistent
                      memory without importing any concrete adapter.
                      When absent, memory-dependent features should be
                      silently skipped.
        """
        self._provider = provider
        self._memory = memory
        log.info("agent_init", agent=self.name)

    # ── Abstract members that every subclass must define ──────────────────

    @property
    @abstractmethod
    def name(self) -> str:
        """Unique stable identifier (e.g. 'planner', 'study_agent')."""
        ...

    @property
    @abstractmethod
    def description(self) -> str:
        """One-sentence responsibility statement."""
        ...

    @property
    @abstractmethod
    def system_prompt(self) -> str:
        """
        Default system prompt injected into every LLM call made by this agent.

        Subclasses may make this a dynamic property if they need to inject
        runtime context (e.g. current date, user name).
        """
        ...

    @abstractmethod
    async def _execute(
        self,
        user_text: str,
        history: list[Message],
        system: str,
    ) -> AgentResponse:
        """
        The agent's actual logic — implement the happy path here.

        BaseAgent.run() calls this and wraps any unexpected exception into
        a failed AgentResponse so callers always get a structured result.

        Args:
            user_text: Raw user input.
            history:   Conversation history at the time of the call.
            system:    Effective system prompt (caller override or self.system_prompt).
        """
        ...

    # ── AgentPort implementation ──────────────────────────────────────────

    async def run(
        self,
        user_text: str,
        history: list[Message],
        system: str = "",
    ) -> AgentResponse:
        """
        Execute the agent with error handling and audit logging.

        If ``system`` is empty, ``self.system_prompt`` is used.
        All unexpected exceptions are caught and returned as a failed
        AgentResponse so the Orchestrator always receives a value.

        Infrastructure errors (ConnectionError, TimeoutError) are
        re-raised so the Orchestrator can surface them to the user.
        """
        effective_system = system if system else self.system_prompt
        cid = get_correlation_id()

        log.info(
            "agent_run_start",
            agent=self.name,
            user_text_preview=user_text[:80],
            correlation_id=cid,
        )

        t0 = time.perf_counter()

        try:
            response = await self._execute(user_text, history, effective_system)
        except (ConnectionError, TimeoutError):
            # Infrastructure errors propagate — the Orchestrator handles them
            raise
        except Exception as exc:
            elapsed = (time.perf_counter() - t0) * 1000
            log.error(
                "agent_run_error",
                agent=self.name,
                error=str(exc),
                latency_ms=round(elapsed, 1),
            )
            return AgentResponse(
                content=f"Agent '{self.name}' encountered an error: {exc}",
                agent_name=self.name,
                success=False,
                error=str(exc),
                latency_ms=elapsed,
            )

        elapsed = (time.perf_counter() - t0) * 1000

        log.info(
            "agent_run_complete",
            agent=self.name,
            success=response.success,
            used_llm=response.used_llm,
            latency_ms=round(elapsed, 1),
            correlation_id=cid,
        )

        return response

    async def health_check(self) -> bool:
        """
        Default health check: delegates to the injected LLM provider.

        Subclasses that depend on additional resources (DB, tools) should
        override this and check those dependencies too.
        """
        try:
            return await self._provider.health_check()
        except Exception:
            return False

    # ── Protected helper — available to all subclasses ────────────────────

    async def _call_llm(
        self,
        messages: list[Message],
        system: str = "",
        temperature: float | None = None,
        max_tokens: int | None = None,
    ) -> LLMResponse:
        """
        Call the injected LLM provider and return the raw LLMResponse.

        Subclasses use this instead of calling self._provider.complete()
        directly so that future cross-cutting concerns (retries, rate
        limiting, token budgeting) can be added here in one place.

        Args:
            messages:    Conversation history to send.
            system:      System message. Empty string = no system message.
            temperature: Per-call override; None = provider default.
            max_tokens:  Per-call override; None = provider default.

        Returns:
            LLMResponse from the provider.

        Raises:
            ConnectionError: Provider unreachable.
            TimeoutError:    Provider did not respond in time.
            RuntimeError:    Other provider-level error.
        """
        audit.llm_call(
            model=self._provider.model_name,
            prompt_tokens=0,   # Will be updated from actual response
            completion_tokens=0,
            latency_ms=0.0,
            agent=self.name,
        )

        response = await self._provider.complete(
            messages=messages,
            system=system,
            temperature=temperature,
            max_tokens=max_tokens,
        )
        return response
