"""
orchestrator/agent_registry.py — Agent Registry.

Maps Domain values to AgentPort implementations so the Orchestrator
can dispatch SINGLE_AGENT requests to the correct specialist agent
without knowing any concrete agent class.

Design decisions:
    - One agent per Domain (last registration wins).
    - get() returns None when no agent is registered for a domain;
      callers decide the fallback (Orchestrator falls back to LLM).
    - has() lets callers guard without calling get().
    - No async: registration is synchronous configuration-time work.
    - Depends only on core ports and orchestrator router — no adapters.
"""

from __future__ import annotations

from paios.core.ports.agent import AgentPort
from paios.observability.logger import get_logger
from paios.orchestrator.router import Domain

log = get_logger(__name__)


class AgentRegistry:
    """
    Registry that maps a Domain to a single AgentPort implementation.

    Usage:
        registry = AgentRegistry()
        registry.register(Domain.KNOWLEDGE, knowledge_agent)
        agent = registry.get(Domain.KNOWLEDGE)   # → AgentPort or None

    Implementor contract:
        - register() silently replaces any previously registered agent
          for the same domain.
        - get() never raises; returns None for unregistered domains.
        - has() is equivalent to ``get(domain) is not None``.
    """

    def __init__(self) -> None:
        self._agents: dict[Domain, AgentPort] = {}

    def register(self, domain: Domain, agent: AgentPort) -> None:
        """
        Register *agent* as the handler for *domain*.

        Replaces any existing registration for the same domain.

        Args:
            domain: The routing domain this agent handles.
            agent:  Any AgentPort implementation.
        """
        log.info(
            "agent_registry_register",
            domain=domain.value,
            agent=agent.name,
        )
        self._agents[domain] = agent

    def get(self, domain: Domain) -> AgentPort | None:
        """
        Return the agent registered for *domain*, or None.

        Args:
            domain: The domain to look up.

        Returns:
            The registered AgentPort, or None if none is registered.
        """
        return self._agents.get(domain)

    def has(self, domain: Domain) -> bool:
        """
        Return True if an agent is registered for *domain*.

        Args:
            domain: The domain to check.
        """
        return domain in self._agents
