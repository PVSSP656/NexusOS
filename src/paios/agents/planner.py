"""
agents/planner.py — PlannerAgent (Phase 2).

Single responsibility:
    Receive a multi-step user request and produce a structured TaskPlan
    by prompting the LLM to reason about decomposition. The plan
    describes *what* should be done; it does NOT execute anything.

Explicitly NOT in scope:
    - Tool execution (Phase 3)
    - Agent delegation (Phase 5)
    - Memory queries (Phase 4)
    - Any I/O beyond the LLM call

Architecture note:
    PlannerAgent inherits from BaseAgent and depends only on the
    LLMProvider port. All LLM calls go through BaseAgent._call_llm().
    The JSON plan emitted by the LLM is parsed here into a TaskPlan
    domain object. If parsing fails, a graceful fallback plan is returned
    so the Orchestrator always receives a valid value.

Plan format (JSON emitted by the LLM):
    {
      "rationale": "...",
      "tasks": [
        {
          "task_id": "t1",
          "description": "...",
          "agent_name": "study_agent",   // optional
          "tool_name": null,             // null in Phase 2
          "parameters": {},              // optional
          "depends_on": [],              // list of task_ids
          "priority": "normal"           // high | normal | low
        }
      ]
    }
"""

from __future__ import annotations

import json

from paios.agents.base import BaseAgent
from paios.core.domain.agent import AgentResponse, Task, TaskPlan, TaskPriority
from paios.core.ports.llm_provider import Message
from paios.observability.logger import get_logger

log = get_logger(__name__)

# ── Constants ─────────────────────────────────────────────────────────────────

_MAX_TASKS = 10          # Guard against runaway planning
_FALLBACK_TASK_ID = "t1"

# ── System prompt ─────────────────────────────────────────────────────────────

_SYSTEM_PROMPT = """\
You are the Planner component of PAIOS — a Personal AI Operating System.
Your ONLY job is to decompose a complex user request into an ordered list
of tasks. You do NOT answer the request. You do NOT execute anything.
You produce a JSON execution plan and nothing else.

Available agents (for agent_name field):
  study_agent    — tracks lectures, DPPs, mocks, weak topics
  memory_agent   — stores and retrieves long-term memory
  knowledge_agent — searches the local knowledge base
  coding_agent   — assists with Python and ML code
  general_agent  — handles general reasoning and explanation

Rules:
1. Output ONLY valid JSON. No preamble, no explanation, no markdown fences.
2. The JSON must match this exact schema:
   {
     "rationale": "<one sentence explaining the decomposition>",
     "tasks": [
       {
         "task_id": "<unique id like t1, t2, ...>",
         "description": "<what this task does, in plain English>",
         "agent_name": "<agent name or null>",
         "tool_name": null,
         "parameters": {},
         "depends_on": [],
         "priority": "normal"
       }
     ]
   }
3. Maximum 10 tasks. If the request needs more, group related steps.
4. Use depends_on to express ordering constraints between task_ids.
5. If the request is simple enough for a single task, use exactly one task.
6. Never invent tool_names — leave them null (tools are not registered yet).
7. priority must be one of: "high", "normal", "low".
"""

# ── Priority mapping ──────────────────────────────────────────────────────────

_PRIORITY_MAP: dict[str, TaskPriority] = {
    "high": TaskPriority.HIGH,
    "normal": TaskPriority.NORMAL,
    "low": TaskPriority.LOW,
}


class PlannerAgent(BaseAgent):
    """
    Decomposes multi-step user requests into structured TaskPlans.

    The LLM is prompted to output a JSON plan. The plan is parsed and
    returned as an AgentResponse with ``plan`` populated. The Orchestrator
    will later hand the plan to an executor (Phase 3+).

    If the LLM output is invalid JSON or structurally broken, a
    single-task fallback plan is returned so the system never hard-fails.
    """

    @property
    def name(self) -> str:
        return "planner"

    @property
    def description(self) -> str:
        return "Decomposes complex requests into ordered task sequences."

    @property
    def system_prompt(self) -> str:
        return _SYSTEM_PROMPT

    # ── AgentPort implementation ──────────────────────────────────────────

    async def _execute(
        self,
        user_text: str,
        history: list[Message],
        system: str,
    ) -> AgentResponse:
        """
        Ask the LLM to decompose ``user_text`` into a TaskPlan.

        The LLM is given only the current user message, not the full
        history, to keep the plan focused on the immediate request.
        """
        # Send only the current user message to the planner — the full
        # history is irrelevant to task decomposition and costs tokens.
        planning_messages = [Message(role="user", content=user_text)]

        llm_response = await self._call_llm(
            messages=planning_messages,
            system=system,
            temperature=0.2,   # Low temperature: we want deterministic structure
        )

        plan = self._parse_plan(user_text, llm_response.content)
        validation_errors = plan.validate()

        if validation_errors:
            log.warning(
                "planner_plan_invalid",
                agent=self.name,
                errors=validation_errors,
                raw_response=llm_response.content[:500],
            )
            # Return fallback plan rather than failing
            plan = self._fallback_plan(user_text)

        log.info(
            "planner_plan_created",
            agent=self.name,
            task_count=plan.task_count,
            rationale=plan.rationale[:100],
        )

        return AgentResponse(
            content=self._plan_summary(plan),
            agent_name=self.name,
            success=True,
            plan=plan,
            model=llm_response.model,
            prompt_tokens=llm_response.prompt_tokens,
            completion_tokens=llm_response.completion_tokens,
            latency_ms=llm_response.latency_ms,
        )

    # ── Private helpers ───────────────────────────────────────────────────

    def _parse_plan(self, original_request: str, raw: str) -> TaskPlan:
        """
        Parse the LLM's JSON output into a TaskPlan.

        Strips markdown fences if the model ignores the "no fences" rule.
        Returns a fallback plan if the JSON is malformed or missing required
        fields rather than raising.
        """
        cleaned = raw.strip()

        # Strip markdown fences if present (some models ignore the rule)
        if cleaned.startswith("```"):
            lines = cleaned.splitlines()
            cleaned = "\n".join(
                line for line in lines
                if not line.startswith("```")
            ).strip()

        try:
            data = json.loads(cleaned)
        except json.JSONDecodeError as exc:
            log.warning(
                "planner_json_parse_failed",
                agent=self.name,
                error=str(exc),
                raw_preview=raw[:200],
            )
            return self._fallback_plan(original_request)

        if not isinstance(data, dict):
            log.warning("planner_json_not_dict", agent=self.name)
            return self._fallback_plan(original_request)

        tasks_raw = data.get("tasks", [])
        if not isinstance(tasks_raw, list):
            log.warning("planner_tasks_not_list", agent=self.name)
            return self._fallback_plan(original_request)

        tasks: list[Task] = []
        for i, t in enumerate(tasks_raw[:_MAX_TASKS]):
            task = self._parse_task(t, fallback_id=f"t{i + 1}")
            if task is not None:
                tasks.append(task)

        return TaskPlan(
            original_request=original_request,
            tasks=tasks,
            rationale=str(data.get("rationale", ""))[:500],
        )

    def _parse_task(
        self, raw: object, fallback_id: str
    ) -> Task | None:
        """
        Parse a single task dict from the LLM plan.

        Returns None if the raw value is not a dict (silently skipped).
        Missing optional fields get safe defaults.
        """
        if not isinstance(raw, dict):
            return None

        task_id = str(raw.get("task_id", fallback_id)).strip() or fallback_id
        description = str(raw.get("description", "Unnamed task")).strip()
        agent_name_raw = raw.get("agent_name")
        agent_name = str(agent_name_raw).strip() if agent_name_raw else None
        tool_name_raw = raw.get("tool_name")
        tool_name = str(tool_name_raw).strip() if tool_name_raw else None
        parameters = raw.get("parameters", {})
        parameters = parameters if isinstance(parameters, dict) else {}
        depends_on = raw.get("depends_on", [])
        depends_on = depends_on if isinstance(depends_on, list) else []
        depends_on = [str(d) for d in depends_on]
        priority_str = str(raw.get("priority", "normal")).lower()
        priority = _PRIORITY_MAP.get(priority_str, TaskPriority.NORMAL)

        return Task(
            task_id=task_id,
            description=description,
            agent_name=agent_name,
            tool_name=tool_name,
            parameters=dict(parameters),
            depends_on=depends_on,
            priority=priority,
        )

    def _fallback_plan(self, original_request: str) -> TaskPlan:
        """
        Return a single-task plan used when LLM output cannot be parsed.

        The Orchestrator can still route this to a general agent for a
        best-effort response rather than failing completely.
        """
        return TaskPlan(
            original_request=original_request,
            tasks=[
                Task(
                    task_id=_FALLBACK_TASK_ID,
                    description=f"Handle request: {original_request[:200]}",
                    agent_name="general_agent",
                )
            ],
            rationale="Fallback plan: LLM output could not be parsed.",
        )

    def _plan_summary(self, plan: TaskPlan) -> str:
        """
        Build a human-readable summary of the plan.

        This becomes AgentResponse.content and is what the Orchestrator
        returns to the user in Phase 2 (until an executor exists).
        """
        if plan.is_empty:
            return "No tasks were generated for this request."

        lines = [f"Plan ({plan.task_count} task(s)):"]
        for i, task in enumerate(plan.tasks, 1):
            agent_str = f" → {task.agent_name}" if task.agent_name else ""
            dep_str = (
                f" [after: {', '.join(task.depends_on)}]"
                if task.depends_on
                else ""
            )
            lines.append(f"  {i}. [{task.task_id}]{agent_str} {task.description}{dep_str}")

        if plan.rationale:
            lines.append(f"\nRationale: {plan.rationale}")

        return "\n".join(lines)
