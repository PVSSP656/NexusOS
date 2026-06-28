"""
tools/base.py — BaseTool abstract class.

BaseTool is the recommended base for all PAIOS tools. It sits between
the abstract ToolPort interface (core/ports/tool.py) and the concrete
tool implementations (calculator.py, file_tools.py, etc.).

What BaseTool adds on top of ToolPort:
    - Structured logging via the observability layer (same pattern as
      BaseAgent). Every tool execution is logged at DEBUG level with
      its name, inputs, success flag, and output preview.
    - A thin execute() wrapper that calls _run() (the happy path
      implemented by subclasses) and stamps the tool_name onto the
      returned ToolResult. This means concrete tools never need to
      remember to set tool_name themselves.
    - The _run() / execute() split mirrors BaseAgent's run() / _execute()
      split: subclasses implement only the happy path; cross-cutting
      concerns live here.

What BaseTool does NOT do:
    - It does not catch exceptions from _run(). Tools must handle their
      own domain errors and return ToolResult(success=False, ...).
      Only genuine infrastructure failures should propagate.
    - It does not enforce the ``parameters`` schema. Each tool documents
      and validates its own expected keys inside _run().
    - It does not interact with the registry or agents.

Subclassing contract:
    class MyTool(BaseTool):
        @property
        def name(self) -> str:
            return "my_tool"

        @property
        def description(self) -> str:
            return "One precise sentence about what this tool does."

        def _run(self, parameters: dict[str, Any]) -> ToolResult:
            # happy path (and domain-level error paths) only
            # return ToolResult(success=True, output=...) or
            # return ToolResult(success=False, error=...)

Architecture note:
    BaseTool depends only on:
        - paios.core.ports.tool   (ToolPort, ToolResult)
        - paios.observability.logger (structured logging)

    No imports from agents/, orchestrator/, adapters/, or config/.
"""

from __future__ import annotations

from abc import abstractmethod
from typing import Any

from paios.core.ports.tool import ToolPort, ToolResult
from paios.observability.logger import get_logger

log = get_logger(__name__)


class BaseTool(ToolPort):
    """
    Concrete base class for all PAIOS tools.

    Wraps _run() with logging and stamps tool_name onto the result.
    Subclasses implement _run() for their logic, and the two required
    abstract properties (name, description) from ToolPort.

    The name property is intentionally re-declared abstract here to
    force subclasses to define it. Python's ABC mechanism requires
    all abstract members to be implemented by a concrete class; since
    BaseTool does not implement name or description, they propagate
    through the MRO and subclasses are still required to provide them.
    """

    # ── ToolPort implementation ───────────────────────────────────────────

    def execute(self, parameters: dict[str, Any]) -> ToolResult:
        """
        Execute the tool, stamp the result, and log the outcome.

        Calls _run() and stamps tool_name onto the returned ToolResult
        so callers always know which tool produced the result.

        Args:
            parameters: Key/value inputs forwarded verbatim to _run().

        Returns:
            ToolResult with tool_name set to self.name. Never raises
            for domain-level errors — those are captured inside _run().
        """
        log.debug(
            "tool_execute_start",
            tool=self.name,
            parameters=parameters,
        )

        result = self._run(parameters)

        # Stamp the tool name — subclasses do not need to know their key
        result.tool_name = self.name

        log.debug(
            "tool_execute_complete",
            tool=self.name,
            success=result.success,
            output_preview=str(result.output)[:120] if result.output is not None else None,
            error=result.error or None,
        )

        return result

    # ── Abstract member for subclasses ────────────────────────────────────

    @abstractmethod
    def _run(self, parameters: dict[str, Any]) -> ToolResult:
        """
        The tool's actual logic — implement the happy (and failure) path here.

        execute() calls this and stamps tool_name onto the result, so
        implementations do not need to set tool_name themselves.

        Args:
            parameters: Key/value inputs. Unknown keys must be silently
                        ignored so callers can pass extra context safely.

        Returns:
            ToolResult(success=True, output=...) on success.
            ToolResult(success=False, error=...) on expected failure.

        Must not raise for domain-level errors. Raise only for genuine
        infrastructure failures (OOM, OS fault) that should abort execution.
        """
        ...
