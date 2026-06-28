"""
core/ports/tool.py — Abstract tool interface and result type.

This is the architectural firewall between the Tool Registry / agents
and any concrete tool implementation (calculator, file, system, etc.).

Design decisions:
    - ToolResult is a pure dataclass with no I/O and no dependencies.
      It carries everything a caller needs to know: success, the output
      value (typed as Any so tools can return strings, numbers, dicts),
      and an optional error message.
    - ToolPort is the abstract base every tool must implement.
      It enforces three contracts: a stable name (used as the registry
      key), a human-readable description (used in agent prompts), and
      an execute() method that NEVER raises for domain-level errors —
      it always returns a ToolResult.
    - execute() is synchronous by design at this layer. The overwhelming
      majority of Phase 3 tools (calculator, clipboard, timer) are CPU-
      or OS-bound and do not benefit from async. Tools that genuinely
      need async I/O (future: web search, file embedding) will be added
      as a separate AsyncToolPort when that phase arrives. This keeps
      the common case simple and avoids spurious async overhead now.
    - No concrete imports belong here. This file has zero dependencies
      outside the Python standard library.

Usage (for implementors):
    from paios.core.ports.tool import ToolPort, ToolResult

    class MyTool(ToolPort):
        @property
        def name(self) -> str:
            return "my_tool"

        @property
        def description(self) -> str:
            return "Does exactly one thing."

        def execute(self, parameters: dict[str, Any]) -> ToolResult:
            ...  # happy path; return ToolResult(success=False, ...) on failure

Usage (for callers — via the registry, never directly):
    result = registry.execute("my_tool", {"param": "value"})
    if result.success:
        print(result.output)
    else:
        print(result.error)
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any


# ── Result type ───────────────────────────────────────────────────────────────

@dataclass
class ToolResult:
    """
    The result returned by any tool execution.

    Mirrors AgentResponse in spirit: always returned, never raises.
    Callers check ``success`` before using ``output``.

    Fields:
        success:   True iff the tool completed without error.
        output:    The tool's return value. Type depends on the tool:
                   CalculatorTool returns a float, FileTool returns a str,
                   etc. None on failure.
        error:     Human-readable error message. Empty string on success.
        tool_name: The name of the tool that produced this result.
                   Populated by the registry, not the tool itself, so
                   that tools do not need to know their own name.
        metadata:  Optional bag for tool-specific extra fields (e.g.
                   expression used, file path read). Not used in the
                   core flow; useful for audit logging and debugging.

    Invariants:
        - success=True  → output is populated, error is empty string.
        - success=False → error is populated, output is None.
        - tool_name is always the stable registry key of the tool.
    """

    success: bool
    output: Any = None
    error: str = ""
    tool_name: str = ""
    metadata: dict[str, Any] = field(default_factory=dict)

    @property
    def failed(self) -> bool:
        """Convenience inverse of success."""
        return not self.success

    def __repr__(self) -> str:
        if self.success:
            return f"ToolResult(tool={self.tool_name!r}, output={self.output!r})"
        return f"ToolResult(tool={self.tool_name!r}, error={self.error!r})"


# ── Abstract port ─────────────────────────────────────────────────────────────

class ToolPort(ABC):
    """
    Abstract interface every PAIOS tool must implement.

    The ToolRegistry accepts and executes only ToolPort instances.
    Agents never import concrete tool classes — they receive the registry
    at construction time and look up tools by name.

    Implementor contract:
        - ``name`` must be unique across the registry (enforced at
          registration time, not here).
        - ``name`` must be stable — task plans reference it by string.
          Changing it is a breaking change that requires a migration.
        - ``description`` is surfaced to the LLM in agent system prompts
          so the model knows what tools are available. Keep it concise
          and precise (one sentence).
        - ``execute()`` must NEVER raise for expected failure conditions
          (bad input, division by zero, file not found, etc.). Return a
          failed ToolResult instead. Only truly unexpected infrastructure
          errors (OOM, segfault) are allowed to propagate.
        - ``execute()`` receives a ``parameters`` dict whose keys are
          tool-specific. Each tool must document its expected keys.
          Unknown keys must be silently ignored so callers can pass
          extra context without breaking the tool.
    """

    @property
    @abstractmethod
    def name(self) -> str:
        """
        Unique, stable registry key for this tool.

        Convention: lowercase with underscores (e.g. 'calculator',
        'read_file', 'get_clipboard'). Used as the lookup key in the
        registry and referenced in TaskPlan.tool_name.
        """
        ...

    @property
    @abstractmethod
    def description(self) -> str:
        """
        One-sentence description for LLM-facing agent system prompts.

        Should answer: "What does this tool do and when should I use it?"
        Example: "Evaluates a safe arithmetic expression and returns the
        numeric result."
        """
        ...

    @abstractmethod
    def execute(self, parameters: dict[str, Any]) -> ToolResult:
        """
        Execute the tool's single responsibility and return a ToolResult.

        Args:
            parameters: Tool-specific key/value inputs. Each concrete
                        tool documents its accepted keys. Implementors
                        must treat unknown keys as no-ops.

        Returns:
            ToolResult — always. The registry stamps tool_name before
            returning to the caller, so implementors may leave it blank.

        Raises:
            Must not raise for domain-level errors. Only infrastructure-
            level panics (memory errors, OS faults) may propagate.
        """
        ...
