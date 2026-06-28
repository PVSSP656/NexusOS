"""
core/ports/agent.py — Abstract interface every PAIOS agent must satisfy.

This is the architectural contract between the Orchestrator and the agent
layer. The Orchestrator depends only on AgentPort — never on concrete
agent classes. This enables:
    - Unit testing the Orchestrator with a fake agent
    - Swapping agent implementations without touching the Orchestrator
    - Parallel development of multiple specialist agents

Every concrete agent (BaseAgent subclasses) must implement all
abstract methods defined here.
"""

from __future__ import annotations

from abc import ABC, abstractmethod

from paios.core.domain.agent import AgentResponse
from paios.core.ports.llm_provider import Message


class AgentPort(ABC):
    """
    Abstract interface for all PAIOS agents.

    The Orchestrator routes RoutedRequests to agents via this interface.
    Agents receive the conversation history and the user's raw text and
    return a structured AgentResponse.

    Implementors:
        - Must not raise on expected failure paths (return success=False).
        - Must populate AgentResponse.agent_name with self.name.
        - Must log their activity via the observability layer.
        - Must never call other agents directly.
        - Must never execute tools that are not explicitly passed to them.
    """

    @property
    @abstractmethod
    def name(self) -> str:
        """
        Unique, stable identifier for this agent.

        Used in logs, audit trails, and dependency references in TaskPlans.
        Convention: lowercase with underscores (e.g. 'planner', 'study_agent').
        """
        ...

    @property
    @abstractmethod
    def description(self) -> str:
        """
        One-sentence human-readable description of this agent's responsibility.

        Displayed in CLI help and used by the Orchestrator when explaining
        routing decisions to the user.
        """
        ...

    @abstractmethod
    async def run(
        self,
        user_text: str,
        history: list[Message],
        system: str = "",
    ) -> AgentResponse:
        """
        Execute the agent's single responsibility.

        Args:
            user_text: The raw user input (already in history, passed
                       separately for convenience).
            history:   Full conversation history (user/assistant pairs).
            system:    Optional system prompt override. If empty, the
                       agent uses its own built-in system prompt.

        Returns:
            AgentResponse — always. Never raises for domain-level errors.
            Propagates only infrastructure errors (ConnectionError, TimeoutError).

        Contract:
            - response.agent_name == self.name
            - response.content is never empty on success
            - response.success is True iff the agent completed its work
            - response.error is populated iff success is False
        """
        ...

    @abstractmethod
    async def health_check(self) -> bool:
        """
        Verify that the agent's dependencies (LLM, tools, DB) are available.

        Returns True if the agent can accept work, False otherwise.
        Must not raise — swallow all exceptions and return False.
        """
        ...
