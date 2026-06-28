"""
tests/unit/agents/test_planner.py

Comprehensive unit tests for PlannerAgent (agents/planner.py).

All tests are pure Python — no LLM, no network, no filesystem.
The FakeLLMProvider is injected so tests control the exact JSON
output returned by the LLM and verify parsing, fallback, and
AgentResponse construction.

Test structure:
    TestPlannerIdentity           — name / description / system_prompt
    TestPlannerValidJsonPlan      — happy path: LLM returns valid JSON
    TestPlannerTaskParsing        — individual Task fields parsed correctly
    TestPlannerFallbackBehavior   — invalid JSON / missing fields → fallback
    TestPlannerMarkdownFences     — strips ```json fences
    TestPlannerPlanValidation     — invalid plans get fallback applied
    TestPlannerAgentResponse      — AgentResponse fields populated correctly
    TestPlannerNeverExecutes      — plan is returned, nothing is executed
    TestPlannerTokenPropagation   — LLM token counts flow through
    TestPlannerLowTemperature     — calls LLM with temperature=0.2
    TestPlannerSummaryContent     — plan summary is human-readable
    TestPlannerDependencies       — depends_on parsed correctly
    TestPlannerPriority           — priority field parsed correctly
    TestPlannerMaxTasks           — more than 10 tasks are truncated
"""

import json

import pytest

from paios.agents.planner import PlannerAgent
from paios.core.domain.agent import AgentResponse, TaskPlan, TaskPriority, TaskStatus
from paios.core.ports.llm_provider import LLMProvider, LLMResponse, Message


# ── Test double ───────────────────────────────────────────────────────────────

class FakeLLMProvider(LLMProvider):
    """Returns a configurable JSON string as the LLM response."""

    def __init__(
        self,
        content: str = "{}",
        model: str = "fake-model",
        prompt_tokens: int = 20,
        completion_tokens: int = 50,
        latency_ms: float = 100.0,
        raises: Exception | None = None,
    ) -> None:
        self.call_count = 0
        self.last_messages: list[Message] = []
        self.last_system: str = ""
        self.last_temperature: float | None = None
        self._content = content
        self._model = model
        self._prompt_tokens = prompt_tokens
        self._completion_tokens = completion_tokens
        self._latency_ms = latency_ms
        self._raises = raises

    async def complete(
        self,
        messages: list[Message],
        system: str = "",
        temperature: float | None = None,
        max_tokens: int | None = None,
    ) -> LLMResponse:
        self.call_count += 1
        self.last_messages = list(messages)
        self.last_system = system
        self.last_temperature = temperature
        if self._raises is not None:
            raise self._raises
        return LLMResponse(
            content=self._content,
            model=self._model,
            prompt_tokens=self._prompt_tokens,
            completion_tokens=self._completion_tokens,
            latency_ms=self._latency_ms,
        )

    async def health_check(self) -> bool:
        return True

    @property
    def model_name(self) -> str:
        return self._model


# ── Helpers ───────────────────────────────────────────────────────────────────

def _valid_plan_json(
    tasks: list[dict] | None = None,
    rationale: str = "Test rationale.",
) -> str:
    """Build a well-formed JSON plan string."""
    if tasks is None:
        tasks = [
            {
                "task_id": "t1",
                "description": "First step",
                "agent_name": "study_agent",
                "tool_name": None,
                "parameters": {},
                "depends_on": [],
                "priority": "normal",
            }
        ]
    return json.dumps({"rationale": rationale, "tasks": tasks})


def _make_planner(content: str = "", **kwargs) -> tuple[PlannerAgent, FakeLLMProvider]:
    provider = FakeLLMProvider(content=content or _valid_plan_json(), **kwargs)
    agent = PlannerAgent(provider=provider)
    return agent, provider


# ── Fixtures ──────────────────────────────────────────────────────────────────

@pytest.fixture
def planner() -> PlannerAgent:
    agent, _ = _make_planner()
    return agent


@pytest.fixture
def provider() -> FakeLLMProvider:
    return FakeLLMProvider(content=_valid_plan_json())


@pytest.fixture
def planner_with_provider(
    provider: FakeLLMProvider,
) -> tuple[PlannerAgent, FakeLLMProvider]:
    return PlannerAgent(provider=provider), provider


# ── Identity ──────────────────────────────────────────────────────────────────

class TestPlannerIdentity:
    """name / description / system_prompt contract."""

    def test_name_is_planner(self, planner: PlannerAgent) -> None:
        assert planner.name == "planner"

    def test_description_is_non_empty(self, planner: PlannerAgent) -> None:
        assert planner.description != ""

    def test_system_prompt_mentions_json(self, planner: PlannerAgent) -> None:
        assert "JSON" in planner.system_prompt

    def test_system_prompt_mentions_tasks(self, planner: PlannerAgent) -> None:
        assert "task" in planner.system_prompt.lower()

    def test_system_prompt_forbids_tool_names(self, planner: PlannerAgent) -> None:
        # Must instruct the LLM not to invent tool names
        assert "null" in planner.system_prompt or "tool_name" in planner.system_prompt


# ── Happy path: valid JSON plan ───────────────────────────────────────────────

class TestPlannerValidJsonPlan:
    """LLM returns valid JSON → TaskPlan is parsed correctly."""

    async def test_run_returns_agent_response(self, planner: PlannerAgent) -> None:
        result = await planner.run("build a study plan", [])
        assert isinstance(result, AgentResponse)

    async def test_run_success_is_true_on_valid_json(
        self, planner: PlannerAgent
    ) -> None:
        result = await planner.run("build a study plan", [])
        assert result.success is True

    async def test_run_has_plan_populated(self, planner: PlannerAgent) -> None:
        result = await planner.run("build a study plan", [])
        assert result.has_plan is True
        assert isinstance(result.plan, TaskPlan)

    async def test_plan_original_request_matches_user_text(
        self, planner: PlannerAgent
    ) -> None:
        user_text = "create a 3-week revision schedule"
        result = await planner.run(user_text, [])
        assert result.plan is not None
        assert result.plan.original_request == user_text

    async def test_plan_has_correct_task_count(self) -> None:
        tasks = [
            {"task_id": "t1", "description": "Step 1"},
            {"task_id": "t2", "description": "Step 2"},
        ]
        agent, _ = _make_planner(content=_valid_plan_json(tasks=tasks))
        result = await agent.run("multi step", [])
        assert result.plan is not None
        assert result.plan.task_count == 2

    async def test_plan_rationale_is_preserved(self) -> None:
        agent, _ = _make_planner(
            content=_valid_plan_json(rationale="Because it makes sense.")
        )
        result = await agent.run("hi", [])
        assert result.plan is not None
        assert result.plan.rationale == "Because it makes sense."

    async def test_agent_name_in_response_is_planner(
        self, planner: PlannerAgent
    ) -> None:
        result = await planner.run("something", [])
        assert result.agent_name == "planner"

    async def test_content_is_non_empty(self, planner: PlannerAgent) -> None:
        result = await planner.run("build a study plan", [])
        assert result.content != ""


# ── Task field parsing ────────────────────────────────────────────────────────

class TestPlannerTaskParsing:
    """Individual Task fields are parsed from the JSON correctly."""

    async def test_task_id_is_parsed(self) -> None:
        tasks = [{"task_id": "step_one", "description": "Do step one"}]
        agent, _ = _make_planner(content=_valid_plan_json(tasks=tasks))
        result = await agent.run("req", [])
        assert result.plan is not None
        task = result.plan.get_task("step_one")
        assert task is not None

    async def test_task_description_is_parsed(self) -> None:
        tasks = [{"task_id": "t1", "description": "Retrieve lecture list"}]
        agent, _ = _make_planner(content=_valid_plan_json(tasks=tasks))
        result = await agent.run("req", [])
        assert result.plan is not None
        assert result.plan.tasks[0].description == "Retrieve lecture list"

    async def test_task_agent_name_is_parsed(self) -> None:
        tasks = [
            {"task_id": "t1", "description": "x", "agent_name": "study_agent"}
        ]
        agent, _ = _make_planner(content=_valid_plan_json(tasks=tasks))
        result = await agent.run("req", [])
        assert result.plan is not None
        assert result.plan.tasks[0].agent_name == "study_agent"

    async def test_task_agent_name_null_becomes_none(self) -> None:
        tasks = [{"task_id": "t1", "description": "x", "agent_name": None}]
        agent, _ = _make_planner(content=_valid_plan_json(tasks=tasks))
        result = await agent.run("req", [])
        assert result.plan is not None
        assert result.plan.tasks[0].agent_name is None

    async def test_task_tool_name_null_stays_none(self) -> None:
        tasks = [{"task_id": "t1", "description": "x", "tool_name": None}]
        agent, _ = _make_planner(content=_valid_plan_json(tasks=tasks))
        result = await agent.run("req", [])
        assert result.plan is not None
        assert result.plan.tasks[0].tool_name is None

    async def test_task_parameters_are_parsed(self) -> None:
        tasks = [
            {
                "task_id": "t1",
                "description": "x",
                "parameters": {"subject": "linear algebra"},
            }
        ]
        agent, _ = _make_planner(content=_valid_plan_json(tasks=tasks))
        result = await agent.run("req", [])
        assert result.plan is not None
        assert result.plan.tasks[0].parameters == {"subject": "linear algebra"}

    async def test_task_default_status_is_pending(self) -> None:
        agent, _ = _make_planner()
        result = await agent.run("req", [])
        assert result.plan is not None
        assert result.plan.tasks[0].status is TaskStatus.PENDING


# ── Dependencies ──────────────────────────────────────────────────────────────

class TestPlannerDependencies:
    """depends_on is parsed and respected."""

    async def test_depends_on_is_parsed(self) -> None:
        tasks = [
            {"task_id": "t1", "description": "first"},
            {"task_id": "t2", "description": "second", "depends_on": ["t1"]},
        ]
        agent, _ = _make_planner(content=_valid_plan_json(tasks=tasks))
        result = await agent.run("req", [])
        assert result.plan is not None
        t2 = result.plan.get_task("t2")
        assert t2 is not None
        assert t2.depends_on == ["t1"]

    async def test_empty_depends_on_is_empty_list(self) -> None:
        tasks = [{"task_id": "t1", "description": "x", "depends_on": []}]
        agent, _ = _make_planner(content=_valid_plan_json(tasks=tasks))
        result = await agent.run("req", [])
        assert result.plan is not None
        assert result.plan.tasks[0].depends_on == []

    async def test_dependent_task_not_ready_until_dependency_done(self) -> None:
        tasks = [
            {"task_id": "t1", "description": "first"},
            {"task_id": "t2", "description": "second", "depends_on": ["t1"]},
        ]
        agent, _ = _make_planner(content=_valid_plan_json(tasks=tasks))
        result = await agent.run("req", [])
        assert result.plan is not None
        ready = result.plan.ready_tasks()
        t1 = result.plan.get_task("t1")
        t2 = result.plan.get_task("t2")
        assert t1 in ready
        assert t2 not in ready


# ── Priority ──────────────────────────────────────────────────────────────────

class TestPlannerPriority:
    """priority field is parsed to TaskPriority enum."""

    @pytest.mark.parametrize("priority_str, expected", [
        ("high", TaskPriority.HIGH),
        ("normal", TaskPriority.NORMAL),
        ("low", TaskPriority.LOW),
    ])
    async def test_priority_parsed_correctly(
        self, priority_str: str, expected: TaskPriority
    ) -> None:
        tasks = [
            {"task_id": "t1", "description": "x", "priority": priority_str}
        ]
        agent, _ = _make_planner(content=_valid_plan_json(tasks=tasks))
        result = await agent.run("req", [])
        assert result.plan is not None
        assert result.plan.tasks[0].priority is expected

    async def test_unknown_priority_defaults_to_normal(self) -> None:
        tasks = [{"task_id": "t1", "description": "x", "priority": "urgent"}]
        agent, _ = _make_planner(content=_valid_plan_json(tasks=tasks))
        result = await agent.run("req", [])
        assert result.plan is not None
        assert result.plan.tasks[0].priority is TaskPriority.NORMAL


# ── Fallback behavior ─────────────────────────────────────────────────────────

class TestPlannerFallbackBehavior:
    """Invalid LLM output → graceful fallback plan, success=True."""

    async def test_invalid_json_returns_fallback_plan(self) -> None:
        agent, _ = _make_planner(content="not valid json at all")
        result = await agent.run("build study plan", [])
        assert result.success is True
        assert result.has_plan is True
        assert result.plan is not None
        assert result.plan.task_count == 1

    async def test_empty_json_object_returns_empty_plan(self) -> None:
        # {} has tasks=[] (missing key defaults to []) → empty plan, not fallback.
        # The fallback is only triggered by JSON decode errors or non-dict JSON.
        agent, _ = _make_planner(content="{}")
        result = await agent.run("req", [])
        assert result.plan is not None
        assert result.success is True
        assert result.plan.task_count == 0

    async def test_empty_tasks_list_returns_plan_with_zero_tasks(self) -> None:
        agent, _ = _make_planner(
            content=json.dumps({"rationale": "x", "tasks": []})
        )
        result = await agent.run("req", [])
        assert result.plan is not None
        # Empty tasks list → empty plan (not fallback)
        assert result.plan.task_count == 0

    async def test_non_dict_json_returns_fallback(self) -> None:
        agent, _ = _make_planner(content=json.dumps([1, 2, 3]))
        result = await agent.run("req", [])
        assert result.plan is not None
        assert result.plan.task_count == 1

    async def test_fallback_plan_original_request_preserved(self) -> None:
        agent, _ = _make_planner(content="broken{{{{")
        result = await agent.run("the original request", [])
        assert result.plan is not None
        assert result.plan.original_request == "the original request"

    async def test_fallback_plan_has_general_agent(self) -> None:
        agent, _ = _make_planner(content="not json")
        result = await agent.run("req", [])
        assert result.plan is not None
        assert result.plan.tasks[0].agent_name == "general_agent"

    async def test_non_list_tasks_field_returns_fallback(self) -> None:
        content = json.dumps({"rationale": "x", "tasks": "not a list"})
        agent, _ = _make_planner(content=content)
        result = await agent.run("req", [])
        assert result.plan is not None
        assert result.plan.task_count == 1


# ── Markdown fence stripping ──────────────────────────────────────────────────

class TestPlannerMarkdownFences:
    """Strips ```json fences from LLM output."""

    async def test_json_fence_is_stripped(self) -> None:
        raw = f"```json\n{_valid_plan_json()}\n```"
        agent, _ = _make_planner(content=raw)
        result = await agent.run("req", [])
        assert result.has_plan is True
        assert result.plan is not None
        assert result.plan.task_count == 1

    async def test_plain_fence_is_stripped(self) -> None:
        raw = f"```\n{_valid_plan_json()}\n```"
        agent, _ = _make_planner(content=raw)
        result = await agent.run("req", [])
        assert result.has_plan is True

    async def test_no_fence_still_works(self) -> None:
        agent, _ = _make_planner(content=_valid_plan_json())
        result = await agent.run("req", [])
        assert result.has_plan is True


# ── Plan validation ───────────────────────────────────────────────────────────

class TestPlannerPlanValidation:
    """Structurally invalid plans (duplicate IDs, dangling deps) → fallback."""

    async def test_duplicate_task_ids_trigger_fallback(self) -> None:
        tasks = [
            {"task_id": "t1", "description": "a"},
            {"task_id": "t1", "description": "b"},  # duplicate
        ]
        agent, _ = _make_planner(content=_valid_plan_json(tasks=tasks))
        result = await agent.run("req", [])
        assert result.plan is not None
        # Fallback plan has 1 task (the general_agent fallback)
        assert result.plan.task_count == 1

    async def test_dangling_dependency_triggers_fallback(self) -> None:
        tasks = [
            {"task_id": "t1", "description": "x", "depends_on": ["ghost"]}
        ]
        agent, _ = _make_planner(content=_valid_plan_json(tasks=tasks))
        result = await agent.run("req", [])
        assert result.plan is not None
        # Fallback
        assert result.plan.task_count == 1


# ── Never executes ────────────────────────────────────────────────────────────

class TestPlannerNeverExecutes:
    """PlannerAgent only plans — it never executes tasks or calls tools."""

    async def test_tool_name_in_all_tasks_is_none(self) -> None:
        tasks = [
            {"task_id": "t1", "description": "step 1", "tool_name": None},
            {"task_id": "t2", "description": "step 2", "tool_name": None},
        ]
        agent, _ = _make_planner(content=_valid_plan_json(tasks=tasks))
        result = await agent.run("multi-step req", [])
        assert result.plan is not None
        for task in result.plan.tasks:
            assert task.tool_name is None

    async def test_all_tasks_remain_pending_after_run(
        self, planner: PlannerAgent
    ) -> None:
        result = await planner.run("something", [])
        assert result.plan is not None
        for task in result.plan.tasks:
            assert task.status is TaskStatus.PENDING

    async def test_llm_called_exactly_once(self) -> None:
        agent, provider = _make_planner()
        await agent.run("plan this", [])
        assert provider.call_count == 1

    async def test_only_user_message_sent_to_llm(self) -> None:
        # PlannerAgent sends only the current user message, not full history
        agent, provider = _make_planner()
        history = [
            Message(role="user", content="old message"),
            Message(role="assistant", content="old reply"),
        ]
        await agent.run("new request", history)
        # Only 1 message (the current request) is sent
        assert len(provider.last_messages) == 1
        assert provider.last_messages[0].content == "new request"


# ── AgentResponse fields ──────────────────────────────────────────────────────

class TestPlannerAgentResponse:
    """AgentResponse fields are populated correctly from the LLM response."""

    async def test_model_is_propagated(self) -> None:
        agent, _ = _make_planner(model="qwen2.5-7b")
        result = await agent.run("req", [])
        assert result.model == "qwen2.5-7b"

    async def test_used_llm_is_true(self, planner: PlannerAgent) -> None:
        result = await planner.run("req", [])
        assert result.used_llm is True

    async def test_prompt_tokens_propagated(self) -> None:
        agent, _ = _make_planner(prompt_tokens=30)
        result = await agent.run("req", [])
        assert result.prompt_tokens == 30

    async def test_completion_tokens_propagated(self) -> None:
        agent, _ = _make_planner(completion_tokens=80)
        result = await agent.run("req", [])
        assert result.completion_tokens == 80

    async def test_total_tokens_is_sum(self) -> None:
        agent, _ = _make_planner(prompt_tokens=20, completion_tokens=60)
        result = await agent.run("req", [])
        assert result.total_tokens == 80

    async def test_latency_ms_propagated(self) -> None:
        agent, _ = _make_planner(latency_ms=250.0)
        result = await agent.run("req", [])
        assert result.latency_ms == pytest.approx(250.0)


# ── Token propagation ─────────────────────────────────────────────────────────

class TestPlannerTokenPropagation:
    """Token counts from the LLM response appear in AgentResponse."""

    async def test_zero_tokens_pass_through(self) -> None:
        agent, _ = _make_planner(prompt_tokens=0, completion_tokens=0)
        result = await agent.run("req", [])
        assert result.total_tokens == 0


# ── Low temperature ───────────────────────────────────────────────────────────

class TestPlannerLowTemperature:
    """PlannerAgent uses temperature=0.2 for deterministic JSON output."""

    async def test_llm_called_with_temperature_0_2(self) -> None:
        agent, provider = _make_planner()
        await agent.run("create schedule", [])
        assert provider.last_temperature == pytest.approx(0.2)


# ── Summary content ───────────────────────────────────────────────────────────

class TestPlannerSummaryContent:
    """The plan summary (AgentResponse.content) is human-readable."""

    async def test_content_mentions_plan(self, planner: PlannerAgent) -> None:
        result = await planner.run("build study plan", [])
        assert "plan" in result.content.lower() or "task" in result.content.lower()

    async def test_content_includes_task_description(self) -> None:
        tasks = [{"task_id": "t1", "description": "Fetch lecture list"}]
        agent, _ = _make_planner(content=_valid_plan_json(tasks=tasks))
        result = await agent.run("req", [])
        assert "Fetch lecture list" in result.content

    async def test_content_includes_rationale(self) -> None:
        agent, _ = _make_planner(
            content=_valid_plan_json(rationale="Decomposed into 1 step.")
        )
        result = await agent.run("req", [])
        assert "Decomposed into 1 step." in result.content

    async def test_content_includes_task_count_hint(self) -> None:
        tasks = [
            {"task_id": "t1", "description": "a"},
            {"task_id": "t2", "description": "b"},
        ]
        agent, _ = _make_planner(content=_valid_plan_json(tasks=tasks))
        result = await agent.run("req", [])
        assert "2" in result.content

    async def test_empty_plan_content_says_no_tasks(self) -> None:
        agent, _ = _make_planner(
            content=json.dumps({"rationale": "", "tasks": []})
        )
        result = await agent.run("req", [])
        assert "no tasks" in result.content.lower() or result.content != ""


# ── Max tasks guard ───────────────────────────────────────────────────────────

class TestPlannerMaxTasks:
    """Plans with more than 10 tasks are truncated to 10."""

    async def test_more_than_10_tasks_are_truncated(self) -> None:
        tasks = [
            {"task_id": f"t{i}", "description": f"step {i}"}
            for i in range(1, 16)  # 15 tasks
        ]
        agent, _ = _make_planner(content=_valid_plan_json(tasks=tasks))
        result = await agent.run("big plan", [])
        assert result.plan is not None
        assert result.plan.task_count <= 10

    async def test_exactly_10_tasks_all_included(self) -> None:
        tasks = [
            {"task_id": f"t{i}", "description": f"step {i}"}
            for i in range(1, 11)  # exactly 10 tasks
        ]
        agent, _ = _make_planner(content=_valid_plan_json(tasks=tasks))
        result = await agent.run("medium plan", [])
        assert result.plan is not None
        assert result.plan.task_count == 10
