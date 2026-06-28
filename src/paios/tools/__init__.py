"""
tools/ — PAIOS Tool System (Phase 3).

This package contains the Tool Framework and all concrete tool implementations.

Public surface:
    BaseTool     — convenience base class for tools that want logging
    ToolRegistry — injectable registry for registering and executing tools
    ToolPort     — abstract interface (re-exported for convenience)
    ToolResult   — result dataclass (re-exported for convenience)

Package layout:
    tools/
    ├── __init__.py      # This file — public API re-exports
    ├── base.py          # BaseTool: ToolPort + structured logging
    ├── registry.py      # ToolRegistry: register, lookup, execute
    └── calculator.py    # CalculatorTool: safe arithmetic evaluation
    # (future tools added here, one file each)

Architecture invariant:
    Nothing in this package may import from agents/, orchestrator/, or
    adapters/. The dependency arrow points inward: tools → core/ports.
    The registry is injected into agents at construction time; it never
    imports them.
"""

from paios.core.ports.tool import ToolPort, ToolResult
from paios.tools.base import BaseTool
from paios.tools.registry import ToolRegistry

__all__ = [
    "BaseTool",
    "ToolPort",
    "ToolRegistry",
    "ToolResult",
]
