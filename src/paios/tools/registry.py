"""
tools/registry.py — PAIOS Tool Registry.

The ToolRegistry is the single coordination point between the agent
layer and the concrete tool implementations. It is a plain Python class
with no global state, no module-level singleton, and no class-level
mutable data — it is designed to be instantiated and injected.

Responsibilities:
    - Register tools by their stable name key.
    - Look up tools by name (returning None rather than raising on miss).
    - Execute a named tool with a parameters dict, returning ToolResult.
    - List registered tools (used by agents to build LLM system prompts).
    - Unregister tools (needed for test isolation and plugin hot-reloading).

Design decisions:
    No global singleton:
        The registry is created in application startup code (CLI or
        factory function) and injected into agents that need tools.
        Tests create a fresh registry per test — no shared mutable state
        between tests, no order dependency, no monkey-patching needed.

    Fail-safe execute():
        execute() never raises for missing tools or tool failures. If
        the tool is not registered, it returns a failed ToolResult with
        a clear error message. The caller (agent/orchestrator) decides
        how to surface that to the user.

    tool_name stamping:
        ToolResult.tool_name is always set to the lookup key after
        execution, even for tools that forget to set it themselves in
        _run(). BaseTool.execute() also sets it; this is belt-and-
        suspenders so callers can always trust tool_name.

    Audit logging:
        Every execute() call is logged via the observability layer's
        audit logger. This satisfies the SRS safety requirement that
        every tool call and its result be written to an append-only log.

    Open/Closed:
        Adding a new tool requires zero changes to this file. Import the
        tool in application startup code, create an instance, and call
        registry.register(tool). Existing tools, the registry API, and
        all callers remain unchanged.

Usage:
    # Application startup
    registry = ToolRegistry()
    registry.register(CalculatorTool())

    # In an agent (injected at construction time)
    result = registry.execute("calculator", {"expression": "2 + 2"})
    if result.success:
        print(result.output)  # 4.0
"""

from __future__ import annotations

from typing import Any

from paios.core.ports.tool import ToolPort, ToolResult
from paios.observability.logger import audit, get_logger

log = get_logger(__name__)


# ── Exceptions ────────────────────────────────────────────────────────────────

class DuplicateToolError(ValueError):
    """
    Raised when a tool is registered under a name that already exists.

    This is a programming error (mis-wired startup code), not a runtime
    condition, so it raises rather than returning a failure value. The
    caller should fix the registration order, not catch this exception.
    """


class ToolNotFoundError(KeyError):
    """
    Raised by get() when a tool name is not in the registry.

    execute() does NOT raise this — it returns a failed ToolResult.
    get() raises it so callers that need a definitive "does this tool
    exist?" answer can distinguish not-found from other errors.
    """


# ── Registry ─────────────────────────────────────────────────────────────────

class ToolRegistry:
    """
    Injectable registry for PAIOS tools.

    Holds a mapping of tool_name → ToolPort. Tools are registered at
    application startup and injected into agents at construction time.

    Thread safety:
        The registry is read-only after startup. If hot-reloading is
        added later, a threading.RLock should guard _tools. For now,
        single-threaded CLI usage needs no synchronisation.

    Usage::

        # Startup
        registry = ToolRegistry()
        registry.register(CalculatorTool())

        # Agent constructor
        def __init__(self, provider, registry):
            self._registry = registry

        # Agent _execute
        result = self._registry.execute("calculator", {"expression": "1+1"})
    """

    def __init__(self) -> None:
        # Private dict — callers must use the public API
        self._tools: dict[str, ToolPort] = {}
        log.debug("tool_registry_init")

    # ── Registration ──────────────────────────────────────────────────────

    def register(self, tool: ToolPort) -> None:
        """
        Register a tool under its name.

        Args:
            tool: Any ToolPort implementor. Its tool.name is used as key.

        Raises:
            DuplicateToolError: If a tool with the same name is already
                registered. Prevents silent overwrites that hide bugs.
            TypeError: If tool is not a ToolPort instance.
        """
        if not isinstance(tool, ToolPort):
            raise TypeError(
                f"Expected a ToolPort instance, got {type(tool).__name__!r}. "
                "All tools must implement ToolPort."
            )

        key = tool.name

        if key in self._tools:
            raise DuplicateToolError(
                f"A tool named {key!r} is already registered. "
                "Unregister it first or use a unique name."
            )

        self._tools[key] = tool
        log.info("tool_registered", tool=key)

    def unregister(self, name: str) -> None:
        """
        Remove a tool from the registry by name.

        Useful for test isolation (remove a tool between tests) and
        plugin hot-reloading (swap an implementation without restart).

        Args:
            name: The tool's stable name key.

        Raises:
            ToolNotFoundError: If no tool with that name is registered.
        """
        if name not in self._tools:
            raise ToolNotFoundError(
                f"Cannot unregister {name!r}: no such tool in the registry."
            )

        del self._tools[name]
        log.info("tool_unregistered", tool=name)

    # ── Lookup ────────────────────────────────────────────────────────────

    def get(self, name: str) -> ToolPort:
        """
        Return the registered tool with the given name.

        Args:
            name: The tool's stable name key.

        Returns:
            The registered ToolPort instance.

        Raises:
            ToolNotFoundError: If no tool with that name is registered.
        """
        try:
            return self._tools[name]
        except KeyError:
            raise ToolNotFoundError(
                f"No tool named {name!r} is registered. "
                f"Registered tools: {sorted(self._tools.keys())}"
            ) from None

    def get_or_none(self, name: str) -> ToolPort | None:
        """
        Return the tool with the given name, or None if not registered.

        Prefer this over get() when absence is a normal condition
        (e.g. checking before executing).
        """
        return self._tools.get(name)

    def is_registered(self, name: str) -> bool:
        """Return True iff a tool with the given name is registered."""
        return name in self._tools

    # ── Execution ─────────────────────────────────────────────────────────

    def execute(
        self,
        name: str,
        parameters: dict[str, Any] | None = None,
    ) -> ToolResult:
        """
        Look up and execute a registered tool. Never raises.

        This is the primary entry point for agents. It handles tool-not-
        found gracefully (returns a failed ToolResult) and writes an
        audit log entry for every invocation, whether it succeeds or not.

        Args:
            name:       The tool's stable name key.
            parameters: Key/value inputs forwarded to tool.execute().
                        Defaults to an empty dict if None.

        Returns:
            ToolResult — always. If the tool is not registered, returns
            ToolResult(success=False, error="No tool named ...").
            If the tool itself returns a failure, that result is returned
            as-is after stamping tool_name and writing the audit log.
        """
        params = parameters or {}

        # Resolve the tool — return a graceful failure if not found
        tool = self._tools.get(name)
        if tool is None:
            error_msg = (
                f"No tool named {name!r} is registered. "
                f"Available: {sorted(self._tools.keys())}"
            )
            log.warning("tool_not_found", tool=name)
            result = ToolResult(
                success=False,
                error=error_msg,
                tool_name=name,
            )
            audit.tool_call(
                tool_name=name,
                inputs=params,
                result=None,
                success=False,
            )
            return result

        # Execute the tool — tool.execute() must not raise for domain errors
        result = tool.execute(params)

        # Belt-and-suspenders: ensure tool_name is always the registry key
        result.tool_name = name

        # Audit every execution — satisfies SRS safety requirement
        audit.tool_call(
            tool_name=name,
            inputs=params,
            result=result.output,
            success=result.success,
        )

        return result

    # ── Introspection ─────────────────────────────────────────────────────

    @property
    def tool_names(self) -> list[str]:
        """Sorted list of registered tool names."""
        return sorted(self._tools.keys())

    @property
    def tool_count(self) -> int:
        """Number of registered tools."""
        return len(self._tools)

    def list_tools(self) -> list[dict[str, str]]:
        """
        Return a list of {name, description} dicts for all registered tools.

        Used by agents to build the tools section of their LLM system
        prompts: "Available tools: calculator — Evaluates arithmetic..."
        """
        return [
            {"name": t.name, "description": t.description}
            for t in sorted(self._tools.values(), key=lambda t: t.name)
        ]

    def __repr__(self) -> str:
        return f"ToolRegistry(tools={self.tool_names})"
