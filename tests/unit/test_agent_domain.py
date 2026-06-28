"""
tests/unit/agents/test_agent_domain.py

Comprehensive unit tests for:
    - Task (domain model)
    - TaskPlan (domain model)
    - AgentResponse (domain model)
    - TaskStatus / TaskPriority (enums)

All tests are pure Python — no LLM, no network, no filesystem.
"""

import pytest

from paios.core.domain.agent import (
    AgentResponse,
    Task,
    TaskPlan,
    TaskPriority,
    TaskStatus,
)


# ── TaskStatus ────────────────────────────────────────────────────────────────

class TestTaskStatus:
    """TaskStatus enum has the correct members and values."""

    def test_all_statuses_exist(self) -> None:
        statuses = {s.value for s in TaskStatus}
        assert statuses == {"pending", "in_progress", "completed", "failed", "skipped"}

    def test_pending_is_default_string_value(self) -> None:
        assert TaskStatus.PENDING.value == "pending"

    def test_completed_value(self) -> None:
        assert TaskStatus.COMPLETED.value == "completed"

    def test_failed_value(self) -> None:
        assert TaskStatus.FAILED.value == "failed"

    def test_skipped_value(self) -> None:
        assert TaskStatus.SKIPPED.value == "skipped"

    def test_in_progress_value(self) -> None:
        assert TaskStatus.IN_PROGRESS.value == "in_progress"


# ── TaskPriority ──────────────────────────────────────────────────────────────

class TestTaskPriority:
    """TaskPriority enum has the correct members."""

    def test_all_priorities_exist(self) -> None:
        priorities = {p.value for p in TaskPriority}
        assert priorities == {"high", "normal", "low"}

    def test_normal_is_default_value(self) -> None:
        assert TaskPriority.NORMAL.value == "normal"


# ── Task ──────────────────────────────────────────────────────────────────────

class TestTaskDefaults:
    """Task defaults are sensible and safe."""

    def test_default_status_is_pending(self) -> None:
        t = Task(task_id="t1", description="Do something")
        assert t.status is TaskStatus.PENDING

    def test_default_priority_is_normal(self) -> None:
        t = Task(task_id="t1", description="Do something")
        assert t.priority is TaskPriority.NORMAL

    def test_default_agent_name_is_none(self) -> None:
        t = Task(task_id="t1", description="Do something")
        assert t.agent_name is None

    def test_default_tool_name_is_none(self) -> None:
        t = Task(task_id="t1", description="Do something")
        assert t.tool_name is None

    def test_default_parameters_is_empty_dict(self) -> None:
        t = Task(task_id="t1", description="Do something")
        assert t.parameters == {}

    def test_default_depends_on_is_empty_list(self) -> None:
        t = Task(task_id="t1", description="Do something")
        assert t.depends_on == []

    def test_default_result_is_none(self) -> None:
        t = Task(task_id="t1", description="Do something")
        assert t.result is None

    def test_default_error_is_none(self) -> None:
        t = Task(task_id="t1", description="Do something")
        assert t.error is None


class TestTaskPredicates:
    """is_pending / is_completed / is_failed match TaskStatus."""

    def test_is_pending_true_on_new_task(self) -> None:
        t = Task(task_id="t1", description="x")
        assert t.is_pending() is True

    def test_is_pending_false_after_completion(self) -> None:
        t = Task(task_id="t1", description="x")
        t.mark_completed()
        assert t.is_pending() is False

    def test_is_completed_false_on_new_task(self) -> None:
        t = Task(task_id="t1", description="x")
        assert t.is_completed() is False

    def test_is_completed_true_after_mark(self) -> None:
        t = Task(task_id="t1", description="x")
        t.mark_completed(result=42)
        assert t.is_completed() is True

    def test_is_failed_false_on_new_task(self) -> None:
        t = Task(task_id="t1", description="x")
        assert t.is_failed() is False

    def test_is_failed_true_after_mark(self) -> None:
        t = Task(task_id="t1", description="x")
        t.mark_failed("something went wrong")
        assert t.is_failed() is True


class TestTaskMutations:
    """mark_completed / mark_failed / mark_skipped set state correctly."""

    def test_mark_completed_sets_status(self) -> None:
        t = Task(task_id="t1", description="x")
        t.mark_completed()
        assert t.status is TaskStatus.COMPLETED

    def test_mark_completed_stores_result(self) -> None:
        t = Task(task_id="t1", description="x")
        t.mark_completed(result={"answer": 42})
        assert t.result == {"answer": 42}

    def test_mark_completed_result_defaults_to_none(self) -> None:
        t = Task(task_id="t1", description="x")
        t.mark_completed()
        assert t.result is None

    def test_mark_failed_sets_status(self) -> None:
        t = Task(task_id="t1", description="x")
        t.mark_failed("timeout")
        assert t.status is TaskStatus.FAILED

    def test_mark_failed_stores_error_message(self) -> None:
        t = Task(task_id="t1", description="x")
        t.mark_failed("LM Studio offline")
        assert t.error == "LM Studio offline"

    def test_mark_skipped_sets_status(self) -> None:
        t = Task(task_id="t1", description="x")
        t.mark_skipped()
        assert t.status is TaskStatus.SKIPPED

    def test_mark_skipped_leaves_result_none(self) -> None:
        t = Task(task_id="t1", description="x")
        t.mark_skipped()
        assert t.result is None


class TestTaskIsReady:
    """is_ready() checks dependency satisfaction correctly."""

    def test_task_with_no_deps_is_always_ready(self) -> None:
        t = Task(task_id="t2", description="x", depends_on=[])
        assert t.is_ready(completed_ids=set()) is True

    def test_task_is_ready_when_dep_completed(self) -> None:
        t = Task(task_id="t2", description="x", depends_on=["t1"])
        assert t.is_ready(completed_ids={"t1"}) is True

    def test_task_not_ready_when_dep_missing(self) -> None:
        t = Task(task_id="t2", description="x", depends_on=["t1"])
        assert t.is_ready(completed_ids=set()) is False

    def test_task_not_ready_when_one_of_two_deps_missing(self) -> None:
        t = Task(task_id="t3", description="x", depends_on=["t1", "t2"])
        assert t.is_ready(completed_ids={"t1"}) is False

    def test_task_ready_when_all_deps_completed(self) -> None:
        t = Task(task_id="t3", description="x", depends_on=["t1", "t2"])
        assert t.is_ready(completed_ids={"t1", "t2"}) is True

    def test_extra_completed_ids_do_not_break_readiness(self) -> None:
        t = Task(task_id="t2", description="x", depends_on=["t1"])
        assert t.is_ready(completed_ids={"t1", "t99"}) is True


# ── TaskPlan ──────────────────────────────────────────────────────────────────

def _make_plan(*descriptions: str) -> TaskPlan:
    """Helper: build a plan with numbered tasks."""
    tasks = [
        Task(task_id=f"t{i + 1}", description=desc)
        for i, desc in enumerate(descriptions)
    ]
    return TaskPlan(original_request="test request", tasks=tasks)


class TestTaskPlanDefaults:
    """TaskPlan defaults are correct."""

    def test_empty_plan_has_zero_task_count(self) -> None:
        plan = TaskPlan(original_request="hi")
        assert plan.task_count == 0

    def test_empty_plan_is_empty(self) -> None:
        plan = TaskPlan(original_request="hi")
        assert plan.is_empty is True

    def test_non_empty_plan_is_not_empty(self) -> None:
        plan = _make_plan("step one")
        assert plan.is_empty is False

    def test_task_count_matches_number_of_tasks(self) -> None:
        plan = _make_plan("a", "b", "c")
        assert plan.task_count == 3

    def test_default_rationale_is_empty_string(self) -> None:
        plan = TaskPlan(original_request="hi")
        assert plan.rationale == ""

    def test_original_request_is_preserved(self) -> None:
        plan = TaskPlan(original_request="build a study plan")
        assert plan.original_request == "build a study plan"


class TestTaskPlanGetTask:
    """get_task() returns the right task or None."""

    def test_get_task_returns_correct_task(self) -> None:
        plan = _make_plan("first", "second")
        task = plan.get_task("t1")
        assert task is not None
        assert task.description == "first"

    def test_get_task_returns_none_for_unknown_id(self) -> None:
        plan = _make_plan("first")
        assert plan.get_task("t99") is None

    def test_get_task_returns_second_task(self) -> None:
        plan = _make_plan("first", "second")
        task = plan.get_task("t2")
        assert task is not None
        assert task.description == "second"


class TestTaskPlanPendingAndReady:
    """pending_tasks() and ready_tasks() return correct subsets."""

    def test_all_tasks_pending_initially(self) -> None:
        plan = _make_plan("a", "b", "c")
        assert len(plan.pending_tasks()) == 3

    def test_completed_task_not_in_pending(self) -> None:
        plan = _make_plan("a", "b")
        plan.tasks[0].mark_completed()
        assert len(plan.pending_tasks()) == 1
        assert plan.tasks[1] in plan.pending_tasks()

    def test_ready_tasks_excludes_tasks_with_unmet_deps(self) -> None:
        t1 = Task(task_id="t1", description="first", depends_on=[])
        t2 = Task(task_id="t2", description="second", depends_on=["t1"])
        plan = TaskPlan(original_request="req", tasks=[t1, t2])
        ready = plan.ready_tasks()
        assert t1 in ready
        assert t2 not in ready

    def test_ready_tasks_includes_task_after_dep_completed(self) -> None:
        t1 = Task(task_id="t1", description="first", depends_on=[])
        t2 = Task(task_id="t2", description="second", depends_on=["t1"])
        plan = TaskPlan(original_request="req", tasks=[t1, t2])
        t1.mark_completed()
        ready = plan.ready_tasks()
        assert t2 in ready

    def test_ready_tasks_on_empty_plan_is_empty(self) -> None:
        plan = TaskPlan(original_request="hi")
        assert plan.ready_tasks() == []

    def test_completed_task_ids_returns_only_completed(self) -> None:
        plan = _make_plan("a", "b", "c")
        plan.tasks[0].mark_completed()
        plan.tasks[2].mark_completed()
        assert plan.completed_task_ids() == {"t1", "t3"}


class TestTaskPlanValidate:
    """validate() catches structural errors."""

    def test_valid_plan_returns_no_errors(self) -> None:
        t1 = Task(task_id="t1", description="a")
        t2 = Task(task_id="t2", description="b", depends_on=["t1"])
        plan = TaskPlan(original_request="req", tasks=[t1, t2])
        assert plan.validate() == []

    def test_duplicate_task_ids_are_flagged(self) -> None:
        t1 = Task(task_id="t1", description="a")
        t2 = Task(task_id="t1", description="b")  # duplicate
        plan = TaskPlan(original_request="req", tasks=[t1, t2])
        errors = plan.validate()
        assert len(errors) == 1
        assert "t1" in errors[0]

    def test_dangling_dependency_is_flagged(self) -> None:
        t1 = Task(task_id="t1", description="a", depends_on=["t99"])
        plan = TaskPlan(original_request="req", tasks=[t1])
        errors = plan.validate()
        assert len(errors) == 1
        assert "t99" in errors[0]

    def test_multiple_errors_are_all_reported(self) -> None:
        t1 = Task(task_id="t1", description="a", depends_on=["ghost"])
        t2 = Task(task_id="t1", description="b")   # duplicate
        plan = TaskPlan(original_request="req", tasks=[t1, t2])
        errors = plan.validate()
        assert len(errors) >= 2

    def test_empty_plan_is_valid(self) -> None:
        plan = TaskPlan(original_request="hi")
        assert plan.validate() == []

    def test_self_dependency_is_not_flagged_by_validate(self) -> None:
        # validate() only checks structural integrity, not logical cycles
        t1 = Task(task_id="t1", description="a", depends_on=["t1"])
        plan = TaskPlan(original_request="req", tasks=[t1])
        # No dangling reference — t1 exists — validate passes
        assert plan.validate() == []


# ── AgentResponse ─────────────────────────────────────────────────────────────

class TestAgentResponseDefaults:
    """AgentResponse has correct defaults for optional fields."""

    def test_success_defaults_to_true(self) -> None:
        r = AgentResponse(content="hello", agent_name="test_agent")
        assert r.success is True

    def test_plan_defaults_to_none(self) -> None:
        r = AgentResponse(content="hello", agent_name="test_agent")
        assert r.plan is None

    def test_error_defaults_to_empty_string(self) -> None:
        r = AgentResponse(content="hello", agent_name="test_agent")
        assert r.error == ""

    def test_model_defaults_to_none(self) -> None:
        r = AgentResponse(content="hello", agent_name="test_agent")
        assert r.model is None

    def test_tokens_default_to_zero(self) -> None:
        r = AgentResponse(content="hello", agent_name="test_agent")
        assert r.prompt_tokens == 0
        assert r.completion_tokens == 0

    def test_latency_defaults_to_zero(self) -> None:
        r = AgentResponse(content="hello", agent_name="test_agent")
        assert r.latency_ms == 0.0


class TestAgentResponseProperties:
    """AgentResponse computed properties."""

    def test_total_tokens_sums_prompt_and_completion(self) -> None:
        r = AgentResponse(
            content="x",
            agent_name="a",
            prompt_tokens=15,
            completion_tokens=7,
        )
        assert r.total_tokens == 22

    def test_used_llm_false_when_model_is_none(self) -> None:
        r = AgentResponse(content="x", agent_name="a")
        assert r.used_llm is False

    def test_used_llm_true_when_model_is_set(self) -> None:
        r = AgentResponse(content="x", agent_name="a", model="qwen2.5-0.5b")
        assert r.used_llm is True

    def test_has_plan_false_when_plan_is_none(self) -> None:
        r = AgentResponse(content="x", agent_name="a")
        assert r.has_plan is False

    def test_has_plan_true_when_plan_is_set(self) -> None:
        plan = TaskPlan(original_request="hi")
        r = AgentResponse(content="x", agent_name="a", plan=plan)
        assert r.has_plan is True

    def test_total_tokens_zero_when_no_llm_call(self) -> None:
        r = AgentResponse(content="x", agent_name="a")
        assert r.total_tokens == 0

    def test_failed_response_can_carry_empty_content(self) -> None:
        r = AgentResponse(
            content="",
            agent_name="a",
            success=False,
            error="something failed",
        )
        assert r.success is False
        assert r.error == "something failed"

    def test_agent_name_is_preserved(self) -> None:
        r = AgentResponse(content="x", agent_name="planner")
        assert r.agent_name == "planner"
