"""
orchestrator/task_executor.py — PAIOS TaskExecutor.

The TaskExecutor is the bridge between a TaskPlan (what to do) and the
ToolRegistry (how to do it).  It receives a fully-constructed plan,
iterates through it in dependency order, and executes each Task's
tool via the registry.

Responsibilities:
    - Iterate the TaskPlan until no PENDING tasks remain.
    - Only execute a Task when Task.is_ready() returns True (all
      dependencies are COMPLETED).
    - Dispatch every execution via ToolRegistry.execute() — never
      directly against a ToolPort implementation.
    - Stamp the ToolResult onto the Task (task.result / task.error)
      using the existing Task domain-model methods.
    - Skip tasks whose dependencies failed (mark them SKIPPED).
    - Return the completed TaskPlan to the caller.

Explicitly NOT in scope:
    - Modifying the Orchestrator.
    - Modifying the CLI.
    - Modifying Agents.
    - Parallel execution (sequential only for now).
    - Async execution (synchronous ToolPort only).

Architecture:
    TaskExecutor depends only on:
        - paios.core.domain.agent   (Task, TaskPlan, TaskStatus)
        - paios.tools.registry      (ToolRegistry, via injected port)
        - paios.observability.logger (structured logging)

    No concrete tool imports. No LLM adapter imports. No config imports.
    This satisfies the Clean Architecture constraint: the executor lives
    in the orchestrator layer and talks only to its own domain model and
    the tool port defined in core/.

Usage::

    from paios.tools.registry import ToolRegistry
    from paios.orchestrator.task_executor import TaskExecutor

    registry = ToolRegistry()
    registry.register(CalculatorTool())

    executor = TaskExecutor(registry=registry)
    completed_plan = executor.execute(plan)
"""

from __future__ import annotations

from paios.core.domain.agent import Task, TaskPlan, TaskStatus
from paios.observability.logger import get_logger
from paios.tools.registry import ToolRegistry

log = get_logger(__name__)

# Maximum guard against infinite loops in malformed plans.
# In practice a plan with N tasks cannot need more than N passes.
_MAX_PASSES = 10_000


class TaskExecutionError(RuntimeError):
    """
    Raised only for executor-level programming errors.

    Domain failures (tool not found, tool returned failure, task
    dependency cycle) are recorded in the plan as FAILED/SKIPPED tasks
    and do NOT raise this exception.  This exception is reserved for
    conditions that indicate a bug in the caller (e.g., passing None
    as a plan).
    """


class TaskExecutor:
    """
    Executes a TaskPlan by dispatching each Task through the ToolRegistry.

    Dependencies are honoured: a Task is only executed once every task_id
    in its ``depends_on`` list has transitioned to COMPLETED.  If a
    dependency fails, all tasks that directly or transitively depend on it
    are SKIPPED.

    All dependencies are injected — no global state, fully testable.

    Usage::

        executor = TaskExecutor(registry=registry)
        completed_plan = executor.execute(plan)
    """

    def __init__(self, registry: ToolRegistry) -> None:
        """
        Args:
            registry: A populated ToolRegistry.  Injected at construction
                      time so tests can pass a fresh, controlled registry
                      without touching any global state.
        """
        if not isinstance(registry, ToolRegistry):
            raise TypeError(
                f"Expected a ToolRegistry instance, got {type(registry).__name__!r}."
            )
        self._registry = registry
        log.debug("task_executor_init", tool_count=registry.tool_count)

    # ── Public API ────────────────────────────────────────────────────────

    def execute(self, plan: TaskPlan) -> TaskPlan:
        """
        Execute every Task in the plan in dependency order.

        Args:
            plan: A TaskPlan produced by PlannerAgent (or any source).
                  The plan is mutated in place — task statuses, results,
                  and errors are written directly onto each Task object.

        Returns:
            The same TaskPlan instance, with every Task now in one of:
            COMPLETED, FAILED, or SKIPPED.

        Raises:
            TaskExecutionError: If ``plan`` is None or structurally
                invalid (duplicate IDs, dangling deps).  This is always
                a programming error in the caller.
        """
        if plan is None:
            raise TaskExecutionError("plan must not be None.")

        # Structural validation — dangling deps / duplicate IDs are bugs
        errors = plan.validate()
        if errors:
            raise TaskExecutionError(
                f"TaskPlan failed structural validation: {errors}"
            )

        if plan.is_empty:
            log.info("task_executor_empty_plan", request=plan.original_request)
            return plan

        log.info(
            "task_executor_start",
            request=plan.original_request,
            task_count=plan.task_count,
        )

        passes = 0
        while plan.pending_tasks():
            passes += 1
            if passes > _MAX_PASSES:  # pragma: no cover — safety net
                log.error("task_executor_cycle_guard_hit", passes=passes)
                break

            ready = plan.ready_tasks()

            if not ready:
                # No ready tasks but pending tasks still exist.
                # This means every remaining pending task has an
                # unsatisfied dependency — either a cycle or all deps failed.
                self._skip_blocked_tasks(plan)
                break

            for task in ready:
                self._execute_task(task)

        log.info(
            "task_executor_complete",
            request=plan.original_request,
            completed=len([t for t in plan.tasks if t.is_completed()]),
            failed=len([t for t in plan.tasks if t.is_failed()]),
            skipped=len([t for t in plan.tasks if t.status is TaskStatus.SKIPPED]),
        )

        return plan

    # ── Private helpers ───────────────────────────────────────────────────

    def _execute_task(self, task: Task) -> None:
        """
        Execute a single ready Task via the ToolRegistry.

        Sets task.status to IN_PROGRESS before calling the tool, then
        transitions to COMPLETED (with the ToolResult stored) or FAILED
        (with the error message stored).

        Args:
            task: A PENDING Task whose dependencies are all COMPLETED.
        """
        log.info(
            "task_execute_start",
            task_id=task.task_id,
            tool=task.tool_name,
            description=task.description,
        )

        # Signal in-flight execution
        task.status = TaskStatus.IN_PROGRESS

        tool_name = task.tool_name

        # Guard: task has no tool assigned
        if not tool_name:
            error = (
                f"Task {task.task_id!r} has no tool_name set. "
                "Cannot execute without a tool."
            )
            log.warning("task_no_tool_name", task_id=task.task_id)
            task.mark_failed(error)
            return

        # Dispatch through the registry — never directly to a ToolPort
        result = self._registry.execute(tool_name, task.parameters)

        if result.success:
            task.mark_completed(result)
            log.info(
                "task_execute_success",
                task_id=task.task_id,
                tool=tool_name,
                output_preview=str(result.output)[:120] if result.output is not None else None,
            )
        else:
            task.mark_failed(result.error)
            log.warning(
                "task_execute_failed",
                task_id=task.task_id,
                tool=tool_name,
                error=result.error,
            )

    def _skip_blocked_tasks(self, plan: TaskPlan) -> None:
        """
        Mark all remaining PENDING tasks as SKIPPED.

        Called when no ready tasks remain but pending tasks still exist —
        meaning every remaining task is blocked by a failed or missing
        dependency.

        Args:
            plan: The plan containing the tasks to skip.
        """
        for task in plan.pending_tasks():
            log.info(
                "task_skipped",
                task_id=task.task_id,
                depends_on=task.depends_on,
            )
            task.mark_skipped()
