"""
orchestrator/orchestrator.py — PAIOS Orchestrator (Module 2.2).

The central coordinator between the Router and all future execution layers.
Every user request flows through here after the Router has classified it.

Responsibilities:
    - Accept a RoutedRequest + conversation history
    - Dispatch to the correct execution path based on IntentCategory
    - If PlannerAgent + TaskExecutor are both injected, use them for MULTI_STEP
    - Return an OrchestratorResponse in all cases

Architecture note:
    The Orchestrator depends only on the LLMProvider abstract interface
    (core/ports/llm_provider.py). No concrete imports from adapters/.
    This satisfies FR-C-02 (swappable LLM) and FR-C-03 (all requests
    route through this layer before any LLM call).

    PlannerAgent and TaskExecutor are optional injected dependencies.
    When absent the existing placeholder behaviour is preserved exactly.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

from paios.core.ports.llm_provider import LLMProvider, LLMResponse, Message
from paios.core.ports.memory import MemoryPort
from paios.observability.logger import get_logger, new_correlation_id
from paios.orchestrator.agent_registry import AgentRegistry
from paios.orchestrator.router import Domain, IntentCategory, RoutedRequest

if TYPE_CHECKING:
    from paios.agents.planner import PlannerAgent
    from paios.orchestrator.task_executor import TaskExecutor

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

    Usage (minimal — Phase 1/2 compatible)::

        from paios.adapters.llm.factory import get_llm_provider
        from paios.orchestrator.orchestrator import Orchestrator

        orchestrator = Orchestrator(provider=get_llm_provider())
        response = await orchestrator.handle(request, messages, system)

    Usage (with planner + executor — Phase 3.5+)::

        orchestrator = Orchestrator(
            provider=get_llm_provider(),
            planner=PlannerAgent(provider=get_llm_provider()),
            executor=TaskExecutor(registry=registry),
        )
        response = await orchestrator.handle(request, messages, system)

    Usage (with memory — Phase 4+)::

        memory = await get_memory_adapter()
        orchestrator = Orchestrator(
            provider=get_llm_provider(),
            memory=memory,
        )
        response = await orchestrator.handle(request, messages, system)
    """

    def __init__(
        self,
        provider: LLMProvider,
        planner: "PlannerAgent | None" = None,
        executor: "TaskExecutor | None" = None,
        memory: MemoryPort | None = None,
        registry: AgentRegistry | None = None,
    ) -> None:
        """
        Args:
            provider: Any ``LLMProvider`` implementation. Inject a fake in
                      unit tests; inject the real one in production.
            planner:  Optional ``PlannerAgent``. When provided (together with
                      ``executor``), MULTI_STEP requests are fully executed.
                      When absent the existing placeholder is returned.
            executor: Optional ``TaskExecutor``. Must be provided together
                      with ``planner`` to enable full execution. If only one
                      of the two is supplied, the placeholder is used.
            memory:   Optional ``MemoryPort``. When provided, the Orchestrator
                      exposes memory to future phases (e.g. DIRECT_QUERY
                      short-circuit for streak/progress queries). When absent,
                      all memory-dependent features are silently skipped.
            registry: Optional ``AgentRegistry``. When provided, SINGLE_AGENT
                      requests are dispatched to the registered specialist agent
                      for the request's domain. When absent (or when no agent
                      is registered for the domain), falls back to a direct LLM
                      call — preserving backward compatibility.
        """
        self._provider = provider
        self._planner = planner
        self._executor = executor
        self._memory = memory
        self._registry = registry
        log.info(
            "orchestrator_init",
            provider=type(provider).__name__,
            planner=type(planner).__name__ if planner is not None else None,
            executor=type(executor).__name__ if executor is not None else None,
            memory=type(memory).__name__ if memory is not None else None,
            registry=type(registry).__name__ if registry is not None else None,
        )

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
                return await self._handle_multi_step(request, messages, system)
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

        If a registry is present and has an agent for the request's domain,
        delegates to that agent. Otherwise falls back to a direct LLM call,
        preserving backward compatibility.
        """
        log.debug("dispatch_single_agent", domain=request.domain.value)

        if self._registry is not None and self._registry.has(request.domain):
            agent = self._registry.get(request.domain)
            # Pass system="" so BaseAgent.run() falls back to the agent's own
            # system_prompt.  The CLI's general PAIOS prompt must not override
            # specialist agents (e.g. KnowledgeAgent uses a grounded-retrieval
            # prompt; receiving the general prompt causes the LLM to ignore the
            # retrieved excerpts and answer from training data instead).
            agent_response = await agent.run(
                user_text=request.text,
                history=messages,
                system="",
            )
            log.debug(
                "agent_dispatch_complete",
                agent=agent.name,
                success=agent_response.success,
            )
            return OrchestratorResponse(
                content=agent_response.content,
                category=request.category,
                domain=request.domain,
                routed_by=request.matched_rule,
                model=agent_response.model,
                total_tokens=agent_response.total_tokens or None,
                latency_ms=agent_response.latency_ms or None,
            )

        return await self._call_provider(request, messages, system)

    async def _handle_multi_step(
        self,
        request: RoutedRequest,
        messages: list[Message],
        system: str,
    ) -> OrchestratorResponse:
        """
        MULTI_STEP execution path.

        When both PlannerAgent and TaskExecutor are injected:
            1. PlannerAgent.run() produces an AgentResponse whose ``.plan``
               field is a TaskPlan.
            2. TaskExecutor.execute() runs every task in the plan.
            3. A deterministic textual summary is built from the completed
               plan — no second LLM call.

        When either dependency is missing the original placeholder is returned,
        preserving full backward compatibility.
        """
        if self._planner is None or self._executor is None:
            # Fallback: one or both dependencies not yet wired.
            log.info(
                "dispatch_multi_step_placeholder",
                matched_rule=request.matched_rule,
            )
            return OrchestratorResponse(
                content=_MULTI_STEP_PLACEHOLDER,
                category=request.category,
                domain=request.domain,
                routed_by=request.matched_rule,
                # model / total_tokens / latency_ms intentionally None
            )

        log.info(
            "dispatch_multi_step_full",
            matched_rule=request.matched_rule,
        )

        # Step 1 — Plan
        agent_response = await self._planner.run(
            user_text=request.text,
            history=messages,
            system=system,
        )

        if not agent_response.success or agent_response.plan is None:
            # Planner failed or produced no plan; return a graceful message.
            log.warning(
                "planner_failed_or_no_plan",
                success=agent_response.success,
                has_plan=agent_response.plan is not None,
                error=agent_response.error,
            )
            content = (
                agent_response.error
                if agent_response.error
                else "Planner did not produce a task plan."
            )
            return OrchestratorResponse(
                content=content,
                category=request.category,
                domain=request.domain,
                routed_by=request.matched_rule,
            )

        # Step 2 — Execute
        completed_plan = self._executor.execute(agent_response.plan)

        # Step 3 — Deterministic summary (no LLM call)
        content = self._summarise_plan(completed_plan)

        return OrchestratorResponse(
            content=content,
            category=request.category,
            domain=request.domain,
            routed_by=request.matched_rule,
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

    @staticmethod
    def _summarise_plan(plan: "TaskPlan") -> str:  # type: ignore[name-defined]  # noqa: F821
        """
        Build a deterministic human-readable summary of a completed TaskPlan.

        No LLM call is made. The summary lists each task, its status, and
        (where available) a short preview of its output or error.

        Args:
            plan: A fully-executed TaskPlan (all tasks COMPLETED/FAILED/SKIPPED).

        Returns:
            A multi-line string suitable for use as OrchestratorResponse.content.
        """
        from paios.core.domain.agent import TaskStatus

        lines: list[str] = [
            f"Completed {plan.task_count} task(s) for: {plan.original_request!r}",
            "",
        ]
        for task in plan.tasks:
            status_label = task.status.value.upper()
            if task.status is TaskStatus.COMPLETED:
                preview = ""
                if task.result is not None:
                    raw = str(task.result.output) if hasattr(task.result, "output") else str(task.result)
                    preview = f" — {raw[:80]}" if raw else ""
                lines.append(f"  [{status_label}] {task.task_id}: {task.description}{preview}")
            elif task.status is TaskStatus.FAILED:
                error_preview = f" — {task.error[:80]}" if task.error else ""
                lines.append(f"  [{status_label}] {task.task_id}: {task.description}{error_preview}")
            else:
                lines.append(f"  [{status_label}] {task.task_id}: {task.description}")

        completed = sum(1 for t in plan.tasks if t.is_completed())
        failed = sum(1 for t in plan.tasks if t.is_failed())
        skipped = sum(
            1 for t in plan.tasks if t.status is TaskStatus.SKIPPED
        )
        lines.append("")
        lines.append(
            f"Summary: {completed} completed, {failed} failed, {skipped} skipped."
        )
        return "\n".join(lines)


# ── Factory ───────────────────────────────────────────────────────────────────

def get_orchestrator() -> Orchestrator:
    """
    Build and return an Orchestrator wired to the configured LLM provider.

    Mirrors the factory pattern used in ``adapters/llm/factory.py``.
    Call this in production code; inject a fake provider in unit tests.

    Note: PlannerAgent, TaskExecutor, and MemoryPort are not wired here.
    The CLI (``cli/app.py``) awaits ``get_memory_adapter()`` and injects
    the result via the ``memory`` parameter.  Wire planner/executor
    explicitly when the full multi-step pipeline is needed.
    """
    from paios.adapters.llm.factory import get_llm_provider  # local import: avoids circular

    return Orchestrator(provider=get_llm_provider())
