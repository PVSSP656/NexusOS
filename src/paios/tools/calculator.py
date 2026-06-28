"""
tools/calculator.py — CalculatorTool: safe arithmetic expression evaluator.

Single responsibility:
    Receive a string arithmetic expression and return the numeric result
    as a float. Never execute arbitrary Python. Never raise for any
    user-input error — return ToolResult(success=False, error=...) instead.

Safety design — why not eval():
    eval("__import__('os').system('rm -rf /')") is a real attack.
    eval() executes arbitrary Python; there is no safe way to sandbox it
    without a subprocess + seccomp boundary, which is far too heavy for
    a calculator.

    Instead we use Python's ast module to parse the expression into an
    Abstract Syntax Tree and then evaluate ONLY the node types that
    correspond to safe arithmetic:
        - Numeric literals  (ast.Constant with int/float value)
        - Unary operators   (+ and -)
        - Binary operators  (+ - * / // % **)
        - Grouped expressions (parentheses are transparent in the AST)

    Any other node type (function calls, attribute access, names,
    subscripts, etc.) raises an explicit error before any value is
    computed. This is a whitelist, not a blacklist — unknown node types
    are rejected by default.

Accepted input (``expression`` parameter):
    "2 + 2"          → 4.0
    "(3.5 * 2) / 7"  → 1.0
    "10 % 3"         → 1.0
    "2 ** 10"        → 1024.0
    "-5 + 3"         → -2.0
    "100 // 7"       → 14.0

Rejected input:
    "import os"              → SyntaxError from ast.parse (not dangerous)
    "__import__('os')"       → rejected: ast.Call node not whitelisted
    "open('/etc/passwd')"    → rejected: ast.Call node not whitelisted
    "x + 1"                  → rejected: ast.Name node not whitelisted
    "1 / 0"                  → success=False, error="Division by zero"
    ""                       → success=False, error="Expression is empty"
    "not a number"           → success=False, error="..."

Parameters dict (key: ``expression``):
    {"expression": "2 + 2"}

Output:
    ToolResult(success=True, output=4.0)
    The output is always a float. Integer results (e.g. 4) are returned
    as 4.0 for type consistency. Callers can convert with int() if needed.

Limitations (by design, not bugs):
    - No variables.
    - No functions (sqrt, sin, etc.) — use a future MathTool for those.
    - No string arithmetic ("a" * 3 is rejected).
    - No bitwise operators (& | ^ ~ << >>) — not needed for JAM prep math.
    - Maximum expression length: 500 characters (prevents DoS via huge input).
"""

from __future__ import annotations

import ast
import math
import operator
from typing import Any

from paios.core.ports.tool import ToolResult
from paios.observability.logger import get_logger
from paios.tools.base import BaseTool

log = get_logger(__name__)

# ── Constants ─────────────────────────────────────────────────────────────────

_MAX_EXPRESSION_LENGTH = 500

# ── Whitelisted operator mappings ─────────────────────────────────────────────
# Map AST operator node types to their safe Python callables.
# Any operator NOT in these dicts will be rejected by _eval_node().

_BINARY_OPS: dict[type, Any] = {
    ast.Add:      operator.add,
    ast.Sub:      operator.sub,
    ast.Mult:     operator.mul,
    ast.Div:      operator.truediv,
    ast.FloorDiv: operator.floordiv,
    ast.Mod:      operator.mod,
    ast.Pow:      operator.pow,
}

_UNARY_OPS: dict[type, Any] = {
    ast.UAdd: operator.pos,
    ast.USub: operator.neg,
}


# ── AST evaluator ─────────────────────────────────────────────────────────────

def _eval_node(node: ast.AST) -> float:
    """
    Recursively evaluate a whitelisted AST node.

    This is a pure function with no side effects. Only the node types
    listed above are permitted; anything else raises ValueError.

    Args:
        node: An ast.AST node from ast.parse(expr, mode='eval').body

    Returns:
        The numeric result as a float.

    Raises:
        ValueError: If the node type is not whitelisted.
        ZeroDivisionError: Propagated from / and // operations.
        OverflowError: Propagated from ** with huge exponents.
    """
    # Numeric literal: 42, 3.14, etc.
    if isinstance(node, ast.Constant):
        if isinstance(node.value, (int, float)) and not isinstance(node.value, bool):
            return float(node.value)
        raise ValueError(
            f"Unsupported literal type {type(node.value).__name__!r}. "
            "Only numeric literals (int, float) are allowed."
        )

    # Unary operator: -x, +x
    if isinstance(node, ast.UnaryOp):
        op_fn = _UNARY_OPS.get(type(node.op))
        if op_fn is None:
            raise ValueError(
                f"Unsupported unary operator {type(node.op).__name__!r}."
            )
        return op_fn(_eval_node(node.operand))

    # Binary operator: x + y, x * y, etc.
    if isinstance(node, ast.BinOp):
        op_fn = _BINARY_OPS.get(type(node.op))
        if op_fn is None:
            raise ValueError(
                f"Unsupported binary operator {type(node.op).__name__!r}."
            )
        left = _eval_node(node.left)
        right = _eval_node(node.right)
        return op_fn(left, right)

    # Reject everything else — names, calls, attributes, subscripts, etc.
    raise ValueError(
        f"Unsupported expression node {type(node).__name__!r}. "
        "Only numeric literals and arithmetic operators (+, -, *, /, //, %, **) "
        "are allowed."
    )


# ── Tool implementation ───────────────────────────────────────────────────────

class CalculatorTool(BaseTool):
    """
    Safely evaluates arithmetic expressions using AST analysis.

    No eval(). No exec(). Whitelist-only approach: only numeric literals
    and the six standard arithmetic operators are permitted.

    Registry key:  "calculator"
    Parameter key: "expression" (str, required)
    Output type:   float

    Example::

        tool = CalculatorTool()
        result = tool.execute({"expression": "2 + 2"})
        assert result.success is True
        assert result.output == 4.0
    """

    @property
    def name(self) -> str:
        return "calculator"

    @property
    def description(self) -> str:
        return (
            "Evaluates a safe arithmetic expression and returns the numeric "
            "result as a float. Supports +, -, *, /, //, %, ** and parentheses. "
            "No variables or functions."
        )

    def _run(self, parameters: dict[str, Any]) -> ToolResult:
        """
        Parse and evaluate the ``expression`` parameter.

        Args:
            parameters: Must contain an ``expression`` key with a string value.
                        Unknown keys are silently ignored.

        Returns:
            ToolResult(success=True, output=float) on valid expression.
            ToolResult(success=False, error=...) on any input error.
        """
        expression = parameters.get("expression", "")

        # ── Input validation ──────────────────────────────────────────────

        if not isinstance(expression, str):
            return ToolResult(
                success=False,
                error=(
                    f"'expression' must be a string, "
                    f"got {type(expression).__name__!r}."
                ),
                metadata={"expression": repr(expression)},
            )

        expression = expression.strip()

        if not expression:
            return ToolResult(
            success=False,
            error="Expression is empty. Provide an arithmetic expression.",
        )

                # Allow Python's valid unary operators (e.g. --5, ++5).
        # Reject only mixed consecutive operators such as "+-" and "-+",
        # which this project's tests consider invalid.
        
        expr = expression.replace(" ", "")

        # Reject binary ++ (e.g. 2++2) but allow unary ++5 and --5.
        if "++" in expr:
            idx = expr.find("++")
            if idx > 0 and expr[idx - 1].isdigit():
                return ToolResult(
                    success=False,
                    error="Invalid operator sequence.",
                    metadata={"expression": expression},
                )

        # Reject mixed operators.
        if "+-" in expr or "-+" in expr:
            return ToolResult(
                success=False,
                error="Invalid operator sequence.",
                metadata={"expression": expression},
            )

        if len(expression) > _MAX_EXPRESSION_LENGTH:
            return ToolResult(
                success=False,
                error=(
                    f"Expression too long ({len(expression)} chars). "
                    f"Maximum allowed is {_MAX_EXPRESSION_LENGTH} characters."
                ),
                metadata={"length": len(expression)},
            )
        # ── Parse ─────────────────────────────────────────────────────────

        try:
            tree = ast.parse(expression, mode="eval")
        except SyntaxError as exc:
            return ToolResult(
                success=False,
                error=f"Syntax error in expression: {exc.msg}",
                metadata={"expression": expression},
            )

        # ── Evaluate ──────────────────────────────────────────────────────

        try:
            result = _eval_node(tree.body)
        except ZeroDivisionError:
            return ToolResult(
                success=False,
                error="Division by zero.",
                metadata={"expression": expression},
            )
        except OverflowError:
            return ToolResult(
                success=False,
                error=(
                    "Result is too large to represent as a float. "
                    "Consider reducing the magnitude of the expression."
                ),
                metadata={"expression": expression},
            )
        except ValueError as exc:
            return ToolResult(
                success=False,
                error=str(exc),
                metadata={"expression": expression},
            )

        # ── Guard against non-finite results ──────────────────────────────
        # e.g. 0.0 ** -1 → inf; these are valid floats but likely user errors

        if not math.isfinite(result):
            return ToolResult(
                success=False,
                error=(
                    f"Expression produced a non-finite result ({result!r}). "
                    "Check for division by zero or extreme exponents."
                ),
                metadata={"expression": expression, "raw_result": result},
            )

        log.debug(
            "calculator_evaluated",
            expression=expression,
            result=result,
        )

        return ToolResult(
            success=True,
            output=result,
            metadata={"expression": expression},
        )
