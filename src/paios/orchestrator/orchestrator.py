"""
orchestrator/orchestrator.py — PAIOS Orchestrator (Module 2.2).

The central coordinator between the Router and all future execution layers.
Every user request flows through here after the Router has classified it.

Responsibilities in Phase 2:
    - Accept a RoutedRequest + conversation history
    - Dispatch to the correct execution path based on IntentCategory
    - Return an OrchestratorResponse in all cases

Explicitly NOT in scope for this phase:
    - Memory / SQLite
    - Tools or tool registry
    - Agents / agent runner
    - Planner / task decomposition
    - RAG / document retrieval

Architecture note:
    The Orchestrator depends only on the LLMProvider abstract interface
    (core/ports/llm_provider.py). No concrete imports from adapters/.
    This satisfies FR-C-02 (swappable LLM) and FR-C-03 (all requests
    route through this layer before any LLM call).
"""

from __future__ import annotations

from dataclasses import dataclass

from paios.core.ports.llm_provider import LLMProvider, LLMResponse, Message
from paios.observability.logger import get_logger, new_correlation_id
from paios.orchestrator.router import Domain, IntentCategory, RoutedRequest

log = get_logger(__name__)

_MULTI_STEP_PLACEHOLDER = "Multi-step execution is not implemented yet."


# ── Response type ────────────────────────────────────────────────────────────

@dataclass
class OrchestratorResponse:
    """
    The result of one orchestrated request.

    ``content`` is always populated.

    LLM metadata fields (model, total_tokens, latency_ms) are None when
    the response was produced without an LLM call (e.g. MULTI_STEP in
    Phase 2). Use the ``used_llm`` property to distinguish the two cases.
    """

    content: str
    category: IntentCategory
    domain: Domain
    routed_by: str              # matched_rule from the originating RoutedRequest
    model: str | None = None
    total_tokens: int | None = None
    latency_ms: float | None = None

    @property
    def used_llm(self) -> bool:
        """True if this response was produced by an LLM call."""
        return self.model is not None


# ── Orchestrator ─────────────────────────────────────────────────────────────

class Orchestrator:
    """
    Central coordinator for all PAIOS requests.

    Accepts a RoutedRequest and the current conversation history, selects
    the execution path, and returns an OrchestratorResponse.

    All dependencies are injected — no globals, fully testable in isolation.

    Usage::

        from paios.adapters.llm.factory import get_llm_provider
        from paios.orchestrator.orchestrator import Orchestrator

        orchestrator = Orchestrator(provider=get_llm_provider())
        response = await orchestrator.handle(request, messages, system)
    """

    def __init__(self, provider: LLMProvider) -> None:
        """
        Args:
            provider: Any ``LLMProvider`` implementation. Inject a fake in
                      unit tests; inject the real one in production.
        """
        self._provider = provider
        log.info("orchestrator_init", provider=type(provider).__name__)

    # ── Public API ────────────────────────────────────────────────────────

    async def handle(
        self,
        request: RoutedRequest,
        messages: list[Message],
        system: str = "",
    ) -> OrchestratorResponse:
        """
        Route and execute a single request.

        Args:
            request:  Classified intent produced by the Router.
            messages: Conversation history (user / assistant turns).
            system:   Optional system prompt prepended to the LLM call.

        Returns:
            An ``OrchestratorResponse`` — always populated, never raises
            unless the underlying LLM provider raises.

        Raises:
            ConnectionError: Provider is unreachable (propagated from adapter).
            TimeoutError:    Provider timed out (propagated from adapter).
            RuntimeError:    Unexpected provider error.
        """
        cid = new_correlation_id()
        log.info(
            "orchestrator_handle",
            category=request.category.value,
            domain=request.domain.value,
            matched_rule=request.matched_rule,
            correlation_id=cid,
        )

        match request.category:
            case IntentCategory.DIRECT_QUERY:
                return await self._handle_direct(request, messages, system)
            case IntentCategory.SINGLE_AGENT:
                return await self._handle_single_agent(request, messages, system)
            case IntentCategory.MULTI_STEP:
                return self._handle_multi_step(request)
            case _:  # pragma: no cover — exhaustive guard for future enum values
                raise ValueError(
                    f"Unhandled IntentCategory: {request.category!r}. "
                    "Update the Orchestrator match block."
                )

    # ── Dispatch paths ────────────────────────────────────────────────────

    async def _handle_direct(
        self,
        request: RoutedRequest,
        messages: list[Message],
        system: str,
    ) -> OrchestratorResponse:
        """
        DIRECT_QUERY execution path.

        Phase 2: delegates straight to the LLM.
        Phase 4+: will short-circuit to Memory / DB before touching the LLM
                  for queries that map to stored data (streak, progress, etc.).
        """
        log.debug("dispatch_direct", matched_rule=request.matched_rule)
        return await self._call_provider(request, messages, system)

    async def _handle_single_agent(
        self,
        request: RoutedRequest,
        messages: list[Message],
        system: str,
    ) -> OrchestratorResponse:
        """
        SINGLE_AGENT execution path.

        Phase 2: one LLM call, no agent wrapper.
        Phase 5+: will select and run the appropriate specialist agent.
        """
        log.debug("dispatch_single_agent", domain=request.domain.value)
        return await self._call_provider(request, messages, system)

    def _handle_multi_step(self, request: RoutedRequest) -> OrchestratorResponse:
        """
        MULTI_STEP execution path.

        Phase 2: returns a placeholder — the Planner is not built yet.
        Phase 3+: will decompose the request into a task sequence via the
                  Planner and delegate each task to the appropriate agent.
        """
        log.info(
            "dispatch_multi_step_placeholder",
            matched_rule=request.matched_rule,
        )
        return OrchestratorResponse(
            content=_MULTI_STEP_PLACEHOLDER,
            category=request.category,
            domain=request.domain,
            routed_by=request.matched_rule,
            # model / total_tokens / latency_ms intentionally None — no LLM used
        )

    # ── Private helpers ───────────────────────────────────────────────────

    async def _call_provider(
        self,
        request: RoutedRequest,
        messages: list[Message],
        system: str,
    ) -> OrchestratorResponse:
        """
        Call the LLM and wrap the result in an OrchestratorResponse.

        Uses only the abstract LLMProvider interface so the concrete
        implementation (LM Studio, OpenAI, etc.) can be swapped freely.
        """
        llm_response: LLMResponse = await self._provider.complete(
            messages=messages,
            system=system,
        )
        log.debug(
            "provider_response",
            model=llm_response.model,
            total_tokens=llm_response.total_tokens,
            latency_ms=round(llm_response.latency_ms, 1),
        )
        return OrchestratorResponse(
            content=llm_response.content,
            category=request.category,
            domain=request.domain,
            routed_by=request.matched_rule,
            model=llm_response.model,
            total_tokens=llm_response.total_tokens,
            latency_ms=llm_response.latency_ms,
        )


# ── Factory ───────────────────────────────────────────────────────────────────

def get_orchestrator() -> Orchestrator:
    """
    Build and return an Orchestrator wired to the configured LLM provider.

    Mirrors the factory pattern used in ``adapters/llm/factory.py``.
    Call this in production code; inject a fake provider in unit tests.
    """
    from paios.adapters.llm.factory import get_llm_provider  # local import: avoids circular

    return Orchestrator(provider=get_llm_provider())
