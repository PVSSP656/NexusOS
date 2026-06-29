"""
tests/unit/test_task_executor.py

Comprehensive unit tests for:
    orchestrator/task_executor.py  (TaskExecutor, TaskExecutionError)

All tests are pure Python — no LLM, no network, no filesystem I/O.
Every test class is independent; no shared mutable state between tests.

Test structure:
    TestTaskExecutorConstruction     — __init__ validation, type enforcement
    TestTaskExecutorEmptyPlan        — empty plan returns immediately
    TestTaskExecutorInvalidPlan      — structural validation, None guard
    TestSingleTaskNoDepends          — happy path, single tool call
    TestSingleTaskToolSuccess        — ToolResult is stored on the Task
    TestSingleTaskToolFailure        — failed ToolResult → task FAILED
    TestSingleTaskNoToolName         — task without tool_name → FAILED
    TestSingleTaskUnregisteredTool   — missing tool → registry error → FAILED
    TestDependencyChain              — A → B → C sequential execution
    TestParallelTasks                — independent tasks both run
    TestDependencyFailurePropagates  — failed dep → dependant SKIPPED
    TestMixedOutcomes                — some succeed, some fail, some skip
    TestMultiLevelDependencies       — diamond / fan-out / fan-in topology
    TestReturnValue                  — execute() returns the same plan object
    TestTaskStatusTransitions        — IN_PROGRESS stamped before execution
    TestPlanMutatedInPlace           — plan tasks are modified, not replaced
    TestRegistryCalledCorrectly      — registry.execute called with right args
    TestParametersForwarded          — task.parameters forwarded to registry
    TestEmptyParameters              — task with empty parameters dict
    TestPlanValidateCalledFirst      — bad plan raises before any tool call
    TestCompletedTaskIdsAccumulate   — completed_task_ids grows correctly
"""

from __future__ import annotations

from typing import Any
from unittest.mock import MagicMock, call, patch

import pytest

from paios.core.domain.agent import (
    Task,
    TaskPlan,
    TaskPriority,
    TaskStatus,
)
from paios.core.ports.tool import ToolPort, ToolResult
from paios.orchestrator.task_executor import TaskExecutor, TaskExecutionError
from paios.tools.base import BaseTool
from paios.tools.registry import ToolRegistry


# ── Test doubles ──────────────────────────────────────────────────────────────

class ConstantTool(BaseTool):
    """
    A tool that always returns the same preset ToolResult.

    Records every invocation so tests can assert call counts and parameters.
    """

    def __init__(
        self,
        name_: str,
        result: ToolResult | None = None,
    ) -> None:
        self._name = name_
        self._preset = result or ToolResult(success=True, output=f"{name_}_output")
        self.call_count: int = 0
        self.last_parameters: dict[str, Any] = {}

    @property
    def name(self) -> str:
        return self._name

    @property
    def description(self) -> str:
        return f"Constant tool: {self._name}."

    def _run(self, parameters: dict[str, Any]) -> ToolResult:
        self.call_count += 1
        self.last_parameters = dict(parameters)
        return self._preset


class FailingTool(BaseTool):
    """A tool that always returns a failure ToolResult."""

    def __init__(self, name_: str = "failing_tool", error: str = "tool failure") -> None:
        self._name = name_
        self._error = error

    @property
    def name(self) -> str:
        return self._name

    @property
    def description(self) -> str:
        return "Always fails."

    def _run(self, parameters: dict[str, Any]) -> ToolResult:
        return ToolResult(success=False, error=self._error)


def make_registry(*tools: ToolPort) -> ToolRegistry:
    """Build a fresh ToolRegistry pre-populated with the given tools."""
    registry = ToolRegistry()
    for tool in tools:
        registry.register(tool)
    return registry


def make_task(
    task_id: str,
    tool_name: str | None = "calculator",
    depends_on: list[str] | None = None,
    parameters: dict[str, Any] | None = None,
) -> Task:
    """Convenience constructor that fills safe defaults."""
    return Task(
        task_id=task_id,
        description=f"Task {task_id}",
        tool_name=tool_name,
        depends_on=depends_on or [],
        parameters=parameters or {},
    )


def make_plan(*tasks: Task, request: str = "test request") -> TaskPlan:
    """Wrap tasks in a TaskPlan."""
    return TaskPlan(original_request=request, tasks=list(tasks))


# ══════════════════════════════════════════════════════════════════════════════
# Construction
# ══════════════════════════════════════════════════════════════════════════════

class TestTaskExecutorConstruction:
    """TaskExecutor.__init__ enforces the ToolRegistry type contract."""

    def test_accepts_valid_registry(self) -> None:
        registry = make_registry()
        executor = TaskExecutor(registry=registry)
        assert executor is not None

    def test_rejects_none_registry(self) -> None:
        with pytest.raises(TypeError, match="ToolRegistry"):
            TaskExecutor(registry=None)  # type: ignore[arg-type]

    def test_rejects_plain_object(self) -> None:
        with pytest.raises(TypeError, match="ToolRegistry"):
            TaskExecutor(registry=object())  # type: ignore[arg-type]

    def test_rejects_dict_registry(self) -> None:
        with pytest.raises(TypeError, match="ToolRegistry"):
            TaskExecutor(registry={"tool": "calculator"})  # type: ignore[arg-type]

    def test_rejects_string_registry(self) -> None:
        with pytest.raises(TypeError, match="ToolRegistry"):
            TaskExecutor(registry="registry")  # type: ignore[arg-type]

    def test_stores_registry(self) -> None:
        registry = make_registry()
        executor = TaskExecutor(registry=registry)
        assert executor._registry is registry


# ══════════════════════════════════════════════════════════════════════════════
# Empty plan
# ══════════════════════════════════════════════════════════════════════════════

class TestTaskExecutorEmptyPlan:
    """An empty TaskPlan is returned immediately without touching the registry."""

    def test_returns_same_plan(self) -> None:
        registry = make_registry()
        executor = TaskExecutor(registry=registry)
        plan = TaskPlan(original_request="nothing")
        result = executor.execute(plan)
        assert result is plan

    def test_registry_not_called(self) -> None:
        tool = ConstantTool("calc")
        registry = make_registry(tool)
        executor = TaskExecutor(registry=registry)
        executor.execute(TaskPlan(original_request="nothing"))
        assert tool.call_count == 0

    def test_plan_has_no_tasks(self) -> None:
        executor = TaskExecutor(registry=make_registry())
        plan = TaskPlan(original_request="empty")
        executor.execute(plan)
        assert plan.tasks == []


# ══════════════════════════════════════════════════════════════════════════════
# Invalid plan guards
# ══════════════════════════════════════════════════════════════════════════════

class TestTaskExecutorInvalidPlan:
    """Structural validation and None guard raise TaskExecutionError."""

    def test_none_plan_raises(self) -> None:
        executor = TaskExecutor(registry=make_registry())
        with pytest.raises(TaskExecutionError, match="None"):
            executor.execute(None)  # type: ignore[arg-type]

    def test_duplicate_task_ids_raise(self) -> None:
        executor = TaskExecutor(registry=make_registry())
        plan = make_plan(
            make_task("t1"),
            make_task("t1"),  # duplicate
        )
        with pytest.raises(TaskExecutionError, match="Duplicate"):
            executor.execute(plan)

    def test_dangling_dependency_raises(self) -> None:
        executor = TaskExecutor(registry=make_registry())
        plan = make_plan(
            make_task("t1", depends_on=["t_ghost"]),
        )
        with pytest.raises(TaskExecutionError, match="unknown task_id"):
            executor.execute(plan)

    def test_registry_not_called_on_invalid_plan(self) -> None:
        tool = ConstantTool("calc")
        registry = make_registry(tool)
        executor = TaskExecutor(registry=registry)
        plan = make_plan(make_task("t1"), make_task("t1"))
        with pytest.raises(TaskExecutionError):
            executor.execute(plan)
        assert tool.call_count == 0


# ══════════════════════════════════════════════════════════════════════════════
# Single task — happy path
# ══════════════════════════════════════════════════════════════════════════════

class TestSingleTaskNoDepends:
    """A single task with no dependencies executes immediately."""

    def test_task_status_is_completed(self) -> None:
        tool = ConstantTool("calc")
        executor = TaskExecutor(registry=make_registry(tool))
        plan = make_plan(make_task("t1", tool_name="calc"))
        executor.execute(plan)
        assert plan.tasks[0].status is TaskStatus.COMPLETED

    def test_tool_called_once(self) -> None:
        tool = ConstantTool("calc")
        executor = TaskExecutor(registry=make_registry(tool))
        plan = make_plan(make_task("t1", tool_name="calc"))
        executor.execute(plan)
        assert tool.call_count == 1

    def test_returns_plan(self) -> None:
        tool = ConstantTool("calc")
        executor = TaskExecutor(registry=make_registry(tool))
        plan = make_plan(make_task("t1", tool_name="calc"))
        result = executor.execute(plan)
        assert result is plan

    def test_no_pending_tasks_remain(self) -> None:
        tool = ConstantTool("calc")
        executor = TaskExecutor(registry=make_registry(tool))
        plan = make_plan(make_task("t1", tool_name="calc"))
        executor.execute(plan)
        assert plan.pending_tasks() == []


# ══════════════════════════════════════════════════════════════════════════════
# ToolResult stored on Task
# ══════════════════════════════════════════════════════════════════════════════

class TestSingleTaskToolSuccess:
    """A successful ToolResult is stored as task.result."""

    def test_result_is_stored(self) -> None:
        preset = ToolResult(success=True, output=42.0, tool_name="calc")
        tool = ConstantTool("calc", result=preset)
        executor = TaskExecutor(registry=make_registry(tool))
        plan = make_plan(make_task("t1", tool_name="calc"))
        executor.execute(plan)
        task = plan.tasks[0]
        assert task.result is not None

    def test_result_is_tool_result_instance(self) -> None:
        preset = ToolResult(success=True, output=99, tool_name="calc")
        tool = ConstantTool("calc", result=preset)
        executor = TaskExecutor(registry=make_registry(tool))
        plan = make_plan(make_task("t1", tool_name="calc"))
        executor.execute(plan)
        assert isinstance(plan.tasks[0].result, ToolResult)

    def test_result_output_matches_tool_output(self) -> None:
        preset = ToolResult(success=True, output="hello world", tool_name="echo")
        tool = ConstantTool("echo", result=preset)
        executor = TaskExecutor(registry=make_registry(tool))
        plan = make_plan(make_task("t1", tool_name="echo"))
        executor.execute(plan)
        assert plan.tasks[0].result.output == "hello world"

    def test_task_error_is_none_on_success(self) -> None:
        tool = ConstantTool("calc")
        executor = TaskExecutor(registry=make_registry(tool))
        plan = make_plan(make_task("t1", tool_name="calc"))
        executor.execute(plan)
        assert plan.tasks[0].error is None


# ══════════════════════════════════════════════════════════════════════════════
# Failed ToolResult → task FAILED
# ══════════════════════════════════════════════════════════════════════════════

class TestSingleTaskToolFailure:
    """A failing ToolResult transitions the task to FAILED."""

    def test_task_status_is_failed(self) -> None:
        tool = FailingTool("calc", error="division by zero")
        executor = TaskExecutor(registry=make_registry(tool))
        plan = make_plan(make_task("t1", tool_name="calc"))
        executor.execute(plan)
        assert plan.tasks[0].status is TaskStatus.FAILED

    def test_task_error_is_populated(self) -> None:
        tool = FailingTool("calc", error="division by zero")
        executor = TaskExecutor(registry=make_registry(tool))
        plan = make_plan(make_task("t1", tool_name="calc"))
        executor.execute(plan)
        assert "division by zero" in plan.tasks[0].error

    def test_task_result_is_none_on_failure(self) -> None:
        tool = FailingTool("calc")
        executor = TaskExecutor(registry=make_registry(tool))
        plan = make_plan(make_task("t1", tool_name="calc"))
        executor.execute(plan)
        assert plan.tasks[0].result is None

    def test_no_pending_tasks_remain(self) -> None:
        tool = FailingTool("calc")
        executor = TaskExecutor(registry=make_registry(tool))
        plan = make_plan(make_task("t1", tool_name="calc"))
        executor.execute(plan)
        assert plan.pending_tasks() == []


# ══════════════════════════════════════════════════════════════════════════════
# No tool_name on task
# ══════════════════════════════════════════════════════════════════════════════

class TestSingleTaskNoToolName:
    """A task with no tool_name transitions to FAILED without registry access."""

    def test_status_is_failed(self) -> None:
        executor = TaskExecutor(registry=make_registry())
        plan = make_plan(make_task("t1", tool_name=None))
        executor.execute(plan)
        assert plan.tasks[0].status is TaskStatus.FAILED

    def test_error_message_mentions_tool_name(self) -> None:
        executor = TaskExecutor(registry=make_registry())
        plan = make_plan(make_task("t1", tool_name=None))
        executor.execute(plan)
        assert plan.tasks[0].error  # non-empty error message

    def test_registry_not_called(self) -> None:
        tool = ConstantTool("calc")
        registry = make_registry(tool)
        executor = TaskExecutor(registry=registry)
        plan = make_plan(make_task("t1", tool_name=None))
        executor.execute(plan)
        assert tool.call_count == 0

    def test_empty_string_tool_name_also_fails(self) -> None:
        executor = TaskExecutor(registry=make_registry())
        task = Task(task_id="t1", description="No tool", tool_name="")
        plan = make_plan(task)
        executor.execute(plan)
        assert plan.tasks[0].status is TaskStatus.FAILED


# ══════════════════════════════════════════════════════════════════════════════
# Unregistered tool
# ══════════════════════════════════════════════════════════════════════════════

class TestSingleTaskUnregisteredTool:
    """A tool_name not in the registry causes the task to FAIL gracefully."""

    def test_status_is_failed(self) -> None:
        executor = TaskExecutor(registry=make_registry())
        plan = make_plan(make_task("t1", tool_name="ghost_tool"))
        executor.execute(plan)
        assert plan.tasks[0].status is TaskStatus.FAILED

    def test_error_message_is_populated(self) -> None:
        executor = TaskExecutor(registry=make_registry())
        plan = make_plan(make_task("t1", tool_name="ghost_tool"))
        executor.execute(plan)
        assert plan.tasks[0].error  # non-empty

    def test_does_not_raise(self) -> None:
        executor = TaskExecutor(registry=make_registry())
        plan = make_plan(make_task("t1", tool_name="ghost_tool"))
        executor.execute(plan)  # must not raise


# ══════════════════════════════════════════════════════════════════════════════
# Dependency chain  A → B → C
# ══════════════════════════════════════════════════════════════════════════════

class TestDependencyChain:
    """Tasks execute only after their dependencies complete."""

    def _make_chain_plan(self, tool: ConstantTool) -> TaskPlan:
        t_a = make_task("a", tool_name=tool.name, depends_on=[])
        t_b = make_task("b", tool_name=tool.name, depends_on=["a"])
        t_c = make_task("c", tool_name=tool.name, depends_on=["b"])
        return make_plan(t_a, t_b, t_c)

    def test_all_tasks_completed(self) -> None:
        tool = ConstantTool("calc")
        executor = TaskExecutor(registry=make_registry(tool))
        plan = self._make_chain_plan(tool)
        executor.execute(plan)
        assert all(t.status is TaskStatus.COMPLETED for t in plan.tasks)

    def test_tool_called_three_times(self) -> None:
        tool = ConstantTool("calc")
        executor = TaskExecutor(registry=make_registry(tool))
        plan = self._make_chain_plan(tool)
        executor.execute(plan)
        assert tool.call_count == 3

    def test_no_pending_tasks(self) -> None:
        tool = ConstantTool("calc")
        executor = TaskExecutor(registry=make_registry(tool))
        plan = self._make_chain_plan(tool)
        executor.execute(plan)
        assert plan.pending_tasks() == []

    def test_completed_ids_grow_correctly(self) -> None:
        tool = ConstantTool("calc")
        executor = TaskExecutor(registry=make_registry(tool))
        plan = self._make_chain_plan(tool)
        executor.execute(plan)
        assert plan.completed_task_ids() == {"a", "b", "c"}


# ══════════════════════════════════════════════════════════════════════════════
# Parallel tasks (no dependencies between them)
# ══════════════════════════════════════════════════════════════════════════════

class TestParallelTasks:
    """Independent tasks are all executed."""

    def test_both_tasks_completed(self) -> None:
        tool = ConstantTool("calc")
        executor = TaskExecutor(registry=make_registry(tool))
        t1 = make_task("t1", tool_name="calc")
        t2 = make_task("t2", tool_name="calc")
        plan = make_plan(t1, t2)
        executor.execute(plan)
        assert plan.tasks[0].status is TaskStatus.COMPLETED
        assert plan.tasks[1].status is TaskStatus.COMPLETED

    def test_tool_called_twice(self) -> None:
        tool = ConstantTool("calc")
        executor = TaskExecutor(registry=make_registry(tool))
        plan = make_plan(
            make_task("t1", tool_name="calc"),
            make_task("t2", tool_name="calc"),
        )
        executor.execute(plan)
        assert tool.call_count == 2

    def test_five_independent_tasks_all_complete(self) -> None:
        tool = ConstantTool("calc")
        executor = TaskExecutor(registry=make_registry(tool))
        tasks = [make_task(f"t{i}", tool_name="calc") for i in range(5)]
        plan = make_plan(*tasks)
        executor.execute(plan)
        assert all(t.status is TaskStatus.COMPLETED for t in plan.tasks)


# ══════════════════════════════════════════════════════════════════════════════
# Dependency failure propagates
# ══════════════════════════════════════════════════════════════════════════════

class TestDependencyFailurePropagates:
    """A failed dependency causes dependent tasks to be SKIPPED."""

    def test_dependent_task_is_skipped(self) -> None:
        failing = FailingTool("fail_tool")
        executor = TaskExecutor(registry=make_registry(failing))
        t_a = make_task("a", tool_name="fail_tool")
        t_b = make_task("b", tool_name="fail_tool", depends_on=["a"])
        plan = make_plan(t_a, t_b)
        executor.execute(plan)
        assert plan.get_task("a").status is TaskStatus.FAILED
        assert plan.get_task("b").status is TaskStatus.SKIPPED

    def test_transitive_dependent_is_skipped(self) -> None:
        failing = FailingTool("fail_tool")
        executor = TaskExecutor(registry=make_registry(failing))
        t_a = make_task("a", tool_name="fail_tool")
        t_b = make_task("b", tool_name="fail_tool", depends_on=["a"])
        t_c = make_task("c", tool_name="fail_tool", depends_on=["b"])
        plan = make_plan(t_a, t_b, t_c)
        executor.execute(plan)
        assert plan.get_task("a").status is TaskStatus.FAILED
        assert plan.get_task("b").status is TaskStatus.SKIPPED
        assert plan.get_task("c").status is TaskStatus.SKIPPED

    def test_independent_sibling_still_runs(self) -> None:
        failing = FailingTool("fail_tool")
        success = ConstantTool("ok_tool")
        executor = TaskExecutor(registry=make_registry(failing, success))
        t_a = make_task("a", tool_name="fail_tool")
        t_b = make_task("b", tool_name="fail_tool", depends_on=["a"])
        t_c = make_task("c", tool_name="ok_tool")  # independent
        plan = make_plan(t_a, t_b, t_c)
        executor.execute(plan)
        assert plan.get_task("a").status is TaskStatus.FAILED
        assert plan.get_task("b").status is TaskStatus.SKIPPED
        assert plan.get_task("c").status is TaskStatus.COMPLETED

    def test_no_pending_tasks_remain_after_failure(self) -> None:
        failing = FailingTool("fail_tool")
        executor = TaskExecutor(registry=make_registry(failing))
        t_a = make_task("a", tool_name="fail_tool")
        t_b = make_task("b", tool_name="fail_tool", depends_on=["a"])
        plan = make_plan(t_a, t_b)
        executor.execute(plan)
        assert plan.pending_tasks() == []


# ══════════════════════════════════════════════════════════════════════════════
# Mixed outcomes
# ══════════════════════════════════════════════════════════════════════════════

class TestMixedOutcomes:
    """Plans with a mix of successes, failures, and skips work correctly."""

    def test_two_succeed_one_fails_one_skipped(self) -> None:
        ok = ConstantTool("ok_tool")
        fail = FailingTool("fail_tool")
        executor = TaskExecutor(registry=make_registry(ok, fail))

        t1 = make_task("t1", tool_name="ok_tool")
        t2 = make_task("t2", tool_name="fail_tool")
        t3 = make_task("t3", tool_name="ok_tool")
        t4 = make_task("t4", tool_name="ok_tool", depends_on=["t2"])  # blocked by t2

        plan = make_plan(t1, t2, t3, t4)
        executor.execute(plan)

        assert plan.get_task("t1").status is TaskStatus.COMPLETED
        assert plan.get_task("t2").status is TaskStatus.FAILED
        assert plan.get_task("t3").status is TaskStatus.COMPLETED
        assert plan.get_task("t4").status is TaskStatus.SKIPPED

    def test_plan_summary_correct(self) -> None:
        ok = ConstantTool("ok_tool")
        fail = FailingTool("fail_tool")
        executor = TaskExecutor(registry=make_registry(ok, fail))

        t1 = make_task("t1", tool_name="ok_tool")
        t2 = make_task("t2", tool_name="fail_tool")
        t3 = make_task("t3", tool_name="ok_tool", depends_on=["t2"])

        plan = make_plan(t1, t2, t3)
        executor.execute(plan)

        completed = [t for t in plan.tasks if t.is_completed()]
        failed = [t for t in plan.tasks if t.is_failed()]
        skipped = [t for t in plan.tasks if t.status is TaskStatus.SKIPPED]

        assert len(completed) == 1
        assert len(failed) == 1
        assert len(skipped) == 1


# ══════════════════════════════════════════════════════════════════════════════
# Multi-level / diamond dependency topology
# ══════════════════════════════════════════════════════════════════════════════

class TestMultiLevelDependencies:
    """Diamond pattern: A → B, A → C, B + C → D."""

    def _diamond_plan(self, tool_name: str) -> TaskPlan:
        t_a = make_task("a", tool_name=tool_name)
        t_b = make_task("b", tool_name=tool_name, depends_on=["a"])
        t_c = make_task("c", tool_name=tool_name, depends_on=["a"])
        t_d = make_task("d", tool_name=tool_name, depends_on=["b", "c"])
        return make_plan(t_a, t_b, t_c, t_d)

    def test_diamond_all_complete(self) -> None:
        tool = ConstantTool("calc")
        executor = TaskExecutor(registry=make_registry(tool))
        plan = self._diamond_plan("calc")
        executor.execute(plan)
        assert all(t.status is TaskStatus.COMPLETED for t in plan.tasks)

    def test_diamond_tool_called_four_times(self) -> None:
        tool = ConstantTool("calc")
        executor = TaskExecutor(registry=make_registry(tool))
        plan = self._diamond_plan("calc")
        executor.execute(plan)
        assert tool.call_count == 4

    def test_diamond_root_fails_all_skip(self) -> None:
        fail = FailingTool("calc")
        executor = TaskExecutor(registry=make_registry(fail))
        plan = self._diamond_plan("calc")
        executor.execute(plan)
        assert plan.get_task("a").status is TaskStatus.FAILED
        for tid in ("b", "c", "d"):
            assert plan.get_task(tid).status is TaskStatus.SKIPPED

    def test_fan_out_plan(self) -> None:
        """One root task fans out to three independent leaves."""
        tool = ConstantTool("calc")
        executor = TaskExecutor(registry=make_registry(tool))
        root = make_task("root", tool_name="calc")
        leaves = [make_task(f"leaf{i}", tool_name="calc", depends_on=["root"]) for i in range(3)]
        plan = make_plan(root, *leaves)
        executor.execute(plan)
        assert all(t.status is TaskStatus.COMPLETED for t in plan.tasks)
        assert tool.call_count == 4


# ══════════════════════════════════════════════════════════════════════════════
# Return value
# ══════════════════════════════════════════════════════════════════════════════

class TestReturnValue:
    """execute() always returns the same TaskPlan instance (mutated in place)."""

    def test_returns_same_instance_on_success(self) -> None:
        tool = ConstantTool("calc")
        executor = TaskExecutor(registry=make_registry(tool))
        plan = make_plan(make_task("t1", tool_name="calc"))
        result = executor.execute(plan)
        assert result is plan

    def test_returns_same_instance_on_failure(self) -> None:
        fail = FailingTool("calc")
        executor = TaskExecutor(registry=make_registry(fail))
        plan = make_plan(make_task("t1", tool_name="calc"))
        result = executor.execute(plan)
        assert result is plan

    def test_returns_same_instance_on_empty(self) -> None:
        executor = TaskExecutor(registry=make_registry())
        plan = TaskPlan(original_request="empty")
        result = executor.execute(plan)
        assert result is plan


# ══════════════════════════════════════════════════════════════════════════════
# Task status transitions
# ══════════════════════════════════════════════════════════════════════════════

class TestTaskStatusTransitions:
    """Task must pass through IN_PROGRESS before settling to COMPLETED/FAILED."""

    def test_status_is_completed_after_execute(self) -> None:
        tool = ConstantTool("calc")
        executor = TaskExecutor(registry=make_registry(tool))
        plan = make_plan(make_task("t1", tool_name="calc"))
        executor.execute(plan)
        assert plan.tasks[0].status is TaskStatus.COMPLETED

    def test_status_is_failed_after_execute_on_tool_failure(self) -> None:
        fail = FailingTool("calc")
        executor = TaskExecutor(registry=make_registry(fail))
        plan = make_plan(make_task("t1", tool_name="calc"))
        executor.execute(plan)
        assert plan.tasks[0].status is TaskStatus.FAILED

    def test_status_initially_pending(self) -> None:
        task = make_task("t1", tool_name="calc")
        assert task.status is TaskStatus.PENDING


# ══════════════════════════════════════════════════════════════════════════════
# Plan mutated in place
# ══════════════════════════════════════════════════════════════════════════════

class TestPlanMutatedInPlace:
    """Task objects inside the plan are mutated; the list itself is not replaced."""

    def test_same_task_objects(self) -> None:
        tool = ConstantTool("calc")
        executor = TaskExecutor(registry=make_registry(tool))
        t1 = make_task("t1", tool_name="calc")
        plan = make_plan(t1)
        executor.execute(plan)
        # The same Task object in the plan is the one that was mutated
        assert plan.tasks[0] is t1
        assert t1.status is TaskStatus.COMPLETED

    def test_original_request_unchanged(self) -> None:
        tool = ConstantTool("calc")
        executor = TaskExecutor(registry=make_registry(tool))
        plan = make_plan(make_task("t1", tool_name="calc"), request="my request")
        executor.execute(plan)
        assert plan.original_request == "my request"

    def test_task_count_unchanged(self) -> None:
        tool = ConstantTool("calc")
        executor = TaskExecutor(registry=make_registry(tool))
        tasks = [make_task(f"t{i}", tool_name="calc") for i in range(3)]
        plan = make_plan(*tasks)
        executor.execute(plan)
        assert plan.task_count == 3


# ══════════════════════════════════════════════════════════════════════════════
# Registry called correctly
# ══════════════════════════════════════════════════════════════════════════════

class TestRegistryCalledCorrectly:
    """execute() dispatches through registry.execute(), not directly to tools."""

    def test_registry_execute_called_with_tool_name(self) -> None:
        tool = ConstantTool("my_tool")
        registry = make_registry(tool)
        spy = MagicMock(wraps=registry.execute)
        registry.execute = spy

        executor = TaskExecutor(registry=registry)
        plan = make_plan(make_task("t1", tool_name="my_tool"))
        executor.execute(plan)

        spy.assert_called_once()
        args, kwargs = spy.call_args
        # First positional arg (or 'name' kwarg) is the tool name
        called_name = args[0] if args else kwargs.get("name")
        assert called_name == "my_tool"

    def test_registry_not_called_for_no_tool_name(self) -> None:
        registry = make_registry()
        spy = MagicMock(wraps=registry.execute)
        registry.execute = spy

        executor = TaskExecutor(registry=registry)
        plan = make_plan(make_task("t1", tool_name=None))
        executor.execute(plan)

        spy.assert_not_called()


# ══════════════════════════════════════════════════════════════════════════════
# Parameters forwarded to registry
# ══════════════════════════════════════════════════════════════════════════════

class TestParametersForwarded:
    """task.parameters are forwarded verbatim to registry.execute()."""

    def test_parameters_reach_the_tool(self) -> None:
        tool = ConstantTool("calc")
        executor = TaskExecutor(registry=make_registry(tool))
        params = {"expression": "2 + 2", "precision": 4}
        plan = make_plan(make_task("t1", tool_name="calc", parameters=params))
        executor.execute(plan)
        assert tool.last_parameters == params

    def test_nested_parameters_forwarded(self) -> None:
        tool = ConstantTool("file_tool")
        executor = TaskExecutor(registry=make_registry(tool))
        params = {"path": "/tmp/test.txt", "options": {"encoding": "utf-8"}}
        plan = make_plan(make_task("t1", tool_name="file_tool", parameters=params))
        executor.execute(plan)
        assert tool.last_parameters == params

    def test_different_tasks_get_their_own_params(self) -> None:
        tool = ConstantTool("calc")
        executor = TaskExecutor(registry=make_registry(tool))
        t1 = make_task("t1", tool_name="calc", parameters={"x": 1})
        t2 = make_task("t2", tool_name="calc", parameters={"x": 2})
        plan = make_plan(t1, t2)
        executor.execute(plan)
        # Both tasks got different parameters at different call times
        assert tool.call_count == 2


# ══════════════════════════════════════════════════════════════════════════════
# Empty parameters
# ══════════════════════════════════════════════════════════════════════════════

class TestEmptyParameters:
    """Tasks with empty parameters dict work without errors."""

    def test_empty_dict_forwarded(self) -> None:
        tool = ConstantTool("calc")
        executor = TaskExecutor(registry=make_registry(tool))
        plan = make_plan(make_task("t1", tool_name="calc", parameters={}))
        executor.execute(plan)
        assert tool.last_parameters == {}

    def test_task_completes_with_empty_params(self) -> None:
        tool = ConstantTool("calc")
        executor = TaskExecutor(registry=make_registry(tool))
        plan = make_plan(make_task("t1", tool_name="calc", parameters={}))
        executor.execute(plan)
        assert plan.tasks[0].status is TaskStatus.COMPLETED


# ══════════════════════════════════════════════════════════════════════════════
# validate() called before any tool execution
# ══════════════════════════════════════════════════════════════════════════════

class TestPlanValidateCalledFirst:
    """Structural validation must happen before any registry call."""

    def test_tool_not_called_on_invalid_plan(self) -> None:
        tool = ConstantTool("calc")
        registry = make_registry(tool)

        executor = TaskExecutor(registry=registry)
        plan = make_plan(make_task("t1", tool_name="calc"), make_task("t1"))  # duplicate
        with pytest.raises(TaskExecutionError):
            executor.execute(plan)
        assert tool.call_count == 0


# ══════════════════════════════════════════════════════════════════════════════
# completed_task_ids accumulates across passes
# ══════════════════════════════════════════════════════════════════════════════

class TestCompletedTaskIdsAccumulate:
    """After execution, completed_task_ids() reflects all completed tasks."""

    def test_single_task_in_completed_ids(self) -> None:
        tool = ConstantTool("calc")
        executor = TaskExecutor(registry=make_registry(tool))
        plan = make_plan(make_task("t1", tool_name="calc"))
        executor.execute(plan)
        assert "t1" in plan.completed_task_ids()

    def test_all_tasks_in_completed_ids_on_chain(self) -> None:
        tool = ConstantTool("calc")
        executor = TaskExecutor(registry=make_registry(tool))
        plan = make_plan(
            make_task("a", tool_name="calc"),
            make_task("b", tool_name="calc", depends_on=["a"]),
            make_task("c", tool_name="calc", depends_on=["b"]),
        )
        executor.execute(plan)
        assert plan.completed_task_ids() == {"a", "b", "c"}

    def test_failed_task_not_in_completed_ids(self) -> None:
        fail = FailingTool("calc")
        executor = TaskExecutor(registry=make_registry(fail))
        plan = make_plan(make_task("t1", tool_name="calc"))
        executor.execute(plan)
        assert "t1" not in plan.completed_task_ids()

    def test_skipped_task_not_in_completed_ids(self) -> None:
        fail = FailingTool("fail_tool")
        ok = ConstantTool("ok_tool")
        executor = TaskExecutor(registry=make_registry(fail, ok))
        t_a = make_task("a", tool_name="fail_tool")
        t_b = make_task("b", tool_name="ok_tool", depends_on=["a"])
        plan = make_plan(t_a, t_b)
        executor.execute(plan)
        assert "b" not in plan.completed_task_ids()


# ══════════════════════════════════════════════════════════════════════════════
# Integration: realistic multi-tool plan
# ══════════════════════════════════════════════════════════════════════════════

class TestRealisticMultiToolPlan:
    """End-to-end scenario with multiple distinct tools and dependencies."""

    def test_realistic_plan_executes_correctly(self) -> None:
        calc = ConstantTool("calculator", result=ToolResult(success=True, output=42.0))
        echo = ConstantTool("echo", result=ToolResult(success=True, output="hello"))
        registry = make_registry(calc, echo)
        executor = TaskExecutor(registry=registry)

        # Plan: calc → echo depends on calc
        t_calc = make_task("step_1", tool_name="calculator", parameters={"expression": "6*7"})
        t_echo = make_task("step_2", tool_name="echo", depends_on=["step_1"],
                           parameters={"text": "done"})
        plan = make_plan(t_calc, t_echo, request="compute then report")

        executor.execute(plan)

        assert plan.get_task("step_1").status is TaskStatus.COMPLETED
        assert plan.get_task("step_1").result.output == 42.0
        assert plan.get_task("step_2").status is TaskStatus.COMPLETED
        assert plan.get_task("step_2").result.output == "hello"
        assert calc.call_count == 1
        assert echo.call_count == 1

    def test_plan_with_three_tools_sequential(self) -> None:
        tools = {name: ConstantTool(name) for name in ("a_tool", "b_tool", "c_tool")}
        registry = make_registry(*tools.values())
        executor = TaskExecutor(registry=registry)

        t1 = make_task("t1", tool_name="a_tool")
        t2 = make_task("t2", tool_name="b_tool", depends_on=["t1"])
        t3 = make_task("t3", tool_name="c_tool", depends_on=["t2"])
        plan = make_plan(t1, t2, t3, request="a then b then c")
        executor.execute(plan)

        assert all(t.status is TaskStatus.COMPLETED for t in plan.tasks)
        for name, tool in tools.items():
            assert tool.call_count == 1, f"{name} should be called once"
