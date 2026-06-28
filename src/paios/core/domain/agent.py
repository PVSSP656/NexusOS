"""
core/domain/agent.py — Agent-layer domain models.

These are pure data classes with zero I/O and zero LLM dependency.
They form the shared vocabulary between the Orchestrator, BaseAgent,
PlannerAgent, and all future specialist agents.

Types defined here:
    AgentResponse — the result every agent must return
    Task          — a single unit of work in an execution plan
    TaskPlan      — an ordered sequence of Tasks produced by the Planner
    TaskStatus    — lifecycle enum for a Task
    TaskPriority  — optional priority annotation for scheduling
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Any


# ── Enumerations ─────────────────────────────────────────────────────────────

class TaskStatus(Enum):
    """Lifecycle states for a single Task within a TaskPlan."""

    PENDING = "pending"       # Not yet executed
    IN_PROGRESS = "in_progress"  # Currently being worked on
    COMPLETED = "completed"   # Successfully finished
    FAILED = "failed"         # Execution failed; see Task.error
    SKIPPED = "skipped"       # Deliberately not run (e.g. dependency failed)


class TaskPriority(Enum):
    """Priority hint for task scheduling (advisory — not enforced in Phase 2)."""

    HIGH = "high"
    NORMAL = "normal"
    LOW = "low"


# ── Core domain models ────────────────────────────────────────────────────────

@dataclass
class Task:
    """
    A single, atomic unit of work within a TaskPlan.

    Each Task represents one step the system should take to fulfil a
    multi-step request. In Phase 2 Tasks are planned but not executed;
    the executor is wired in Phase 3 (Tool Registry) and Phase 5 (Agents).

    Invariants:
        - ``task_id`` must be unique within its TaskPlan.
        - ``description`` is a human-readable string (used in logging and UI).
        - ``depends_on`` references other task_ids in the same plan.
        - ``agent_name`` is the name of the agent that should execute this task
          (or None if not yet assigned — valid in planning-only phase).
        - ``tool_name`` is the tool to invoke inside the agent (None until
          the Tool Registry exists in Phase 3).
        - ``parameters`` carry the inputs the tool or agent needs.
        - ``result`` and ``error`` are populated after execution.
        - ``status`` defaults to PENDING; only the executor may change it.
    """

    task_id: str
    description: str
    agent_name: str | None = None
    tool_name: str | None = None
    parameters: dict[str, Any] = field(default_factory=dict)
    depends_on: list[str] = field(default_factory=list)
    priority: TaskPriority = TaskPriority.NORMAL
    status: TaskStatus = TaskStatus.PENDING
    result: Any = None
    error: str | None = None

    # ── Convenience predicates ────────────────────────────────────────────

    def is_pending(self) -> bool:
        return self.status is TaskStatus.PENDING

    def is_completed(self) -> bool:
        return self.status is TaskStatus.COMPLETED

    def is_failed(self) -> bool:
        return self.status is TaskStatus.FAILED

    def is_ready(self, completed_ids: set[str]) -> bool:
        """
        Return True if all dependencies have been completed.

        Args:
            completed_ids: Set of task_ids already in COMPLETED state.
        """
        return all(dep in completed_ids for dep in self.depends_on)

    def mark_completed(self, result: Any = None) -> None:
        """Transition to COMPLETED and store the result."""
        self.status = TaskStatus.COMPLETED
        self.result = result

    def mark_failed(self, error: str) -> None:
        """Transition to FAILED and record the error message."""
        self.status = TaskStatus.FAILED
        self.error = error

    def mark_skipped(self) -> None:
        """Transition to SKIPPED (dependency failed)."""
        self.status = TaskStatus.SKIPPED


@dataclass
class TaskPlan:
    """
    An ordered sequence of Tasks produced by PlannerAgent.

    The plan describes *what* should be done, not *how* — execution is
    deferred to Phase 3+. The Orchestrator will receive this plan and
    pass it to an executor when one exists.

    Invariants:
        - ``original_request`` preserves the raw user text.
        - ``tasks`` are ordered: earlier indices should be executed first
          (unless dependency analysis reorders them).
        - ``rationale`` is the planner's explanation of why it chose
          this decomposition (useful for debugging and user transparency).
        - No two tasks share the same task_id within a plan.
    """

    original_request: str
    tasks: list[Task] = field(default_factory=list)
    rationale: str = ""

    # ── Plan-level queries ────────────────────────────────────────────────

    @property
    def task_count(self) -> int:
        """Number of tasks in this plan."""
        return len(self.tasks)

    @property
    def is_empty(self) -> bool:
        """True when the plan contains no tasks."""
        return len(self.tasks) == 0

    def get_task(self, task_id: str) -> Task | None:
        """Return the Task with the given id, or None if not found."""
        for task in self.tasks:
            if task.task_id == task_id:
                return task
        return None

    def pending_tasks(self) -> list[Task]:
        """Return all tasks still in PENDING state."""
        return [t for t in self.tasks if t.is_pending()]

    def completed_task_ids(self) -> set[str]:
        """Return the set of task_ids that have been COMPLETED."""
        return {t.task_id for t in self.tasks if t.is_completed()}

    def ready_tasks(self) -> list[Task]:
        """
        Return all PENDING tasks whose dependencies are satisfied.

        A task is ready when every task_id in its ``depends_on`` list
        is present in ``completed_task_ids()``.
        """
        done = self.completed_task_ids()
        return [t for t in self.tasks if t.is_pending() and t.is_ready(done)]

    def validate(self) -> list[str]:
        """
        Run structural integrity checks on the plan.

        Returns a list of error strings. An empty list means the plan is
        structurally valid (but not necessarily semantically correct).

        Checks performed:
            - No duplicate task_ids
            - All depends_on references point to existing task_ids
        """
        errors: list[str] = []
        ids = [t.task_id for t in self.tasks]

        # Duplicate IDs
        seen: set[str] = set()
        for tid in ids:
            if tid in seen:
                errors.append(f"Duplicate task_id: {tid!r}")
            seen.add(tid)

        # Dangling dependency references
        id_set = set(ids)
        for task in self.tasks:
            for dep in task.depends_on:
                if dep not in id_set:
                    errors.append(
                        f"Task {task.task_id!r} depends on unknown task_id {dep!r}"
                    )

        return errors


@dataclass
class AgentResponse:
    """
    The result returned by any agent after completing (or failing) its work.

    Every agent — BaseAgent subclass or otherwise — must return one of
    these. The Orchestrator uses it to build the final OrchestratorResponse.

    Fields:
        content:       The human-readable response text. Always populated.
        agent_name:    Name of the agent that produced this response.
        success:       True if the agent completed without error.
        plan:          If the agent produced a TaskPlan (e.g. Planner),
                       it is attached here. None for simple text responses.
        error:         Populated when success is False; empty string otherwise.
        model:         The LLM model identifier used, if any (None for
                       agents that do not call the LLM).
        prompt_tokens: Tokens consumed in the prompt (0 if no LLM call).
        completion_tokens: Tokens produced (0 if no LLM call).
        latency_ms:    Wall-clock time in milliseconds (0.0 if no LLM call).
    """

    content: str
    agent_name: str
    success: bool = True
    plan: TaskPlan | None = None
    error: str = ""
    model: str | None = None
    prompt_tokens: int = 0
    completion_tokens: int = 0
    latency_ms: float = 0.0

    @property
    def total_tokens(self) -> int:
        return self.prompt_tokens + self.completion_tokens

    @property
    def used_llm(self) -> bool:
        """True when the agent made at least one LLM call."""
        return self.model is not None

    @property
    def has_plan(self) -> bool:
        """True when this response contains an execution plan."""
        return self.plan is not None
