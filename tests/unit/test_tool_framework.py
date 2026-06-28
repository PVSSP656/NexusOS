"""
tests/unit/tools/test_tool_framework.py

Comprehensive unit tests for the Phase 3 Tool Framework:
    - core/ports/tool.py      (ToolPort, ToolResult)
    - tools/base.py           (BaseTool)
    - tools/registry.py       (ToolRegistry, DuplicateToolError, ToolNotFoundError)
    - tools/calculator.py     (CalculatorTool)

All tests are pure Python — no LLM, no network, no filesystem I/O.
Every test class is independent; no shared mutable state between tests.

Test structure:
    TestToolResult              — dataclass shape, invariants, helpers
    TestToolPortContract        — abstract interface enforcement
    TestBaseToolLogging         — BaseTool execute() wrapper behaviour
    TestBaseToolNameStamping    — tool_name always set by execute()
    TestRegistryRegistration    — register / unregister lifecycle
    TestRegistryDuplicates      — duplicate name raises DuplicateToolError
    TestRegistryLookup          — get / get_or_none / is_registered
    TestRegistryExecution       — execute() happy path and not-found
    TestRegistryAuditLogging    — audit.tool_call is always written
    TestRegistryIntrospection   — tool_names, tool_count, list_tools
    TestRegistryOpenClosed      — adding a tool needs no registry changes
    TestCalculatorHappyPath     — valid arithmetic expressions
    TestCalculatorOperators     — every whitelisted operator
    TestCalculatorPrecedence    — parentheses and operator precedence
    TestCalculatorInvalidInput  — type errors, empty, too long
    TestCalculatorSyntaxErrors  — malformed expressions
    TestCalculatorDivisionByZero — / 0, // 0, % 0
    TestCalculatorSecurity      — eval injection attempts all rejected
    TestCalculatorEdgeCases     — boundary values, large numbers, floats
    TestCalculatorNonFinite     — inf / nan results are failures
    TestCalculatorRegistration  — integrates correctly with ToolRegistry
"""

from __future__ import annotations

from typing import Any
from unittest.mock import MagicMock, patch

import pytest

from paios.core.ports.tool import ToolPort, ToolResult
from paios.tools.base import BaseTool
from paios.tools.calculator import CalculatorTool, _eval_node
from paios.tools.registry import (
    DuplicateToolError,
    ToolNotFoundError,
    ToolRegistry,
)

import ast


# ── Test doubles ──────────────────────────────────────────────────────────────

class SpyTool(BaseTool):
    """
    Minimal concrete tool for testing BaseTool and ToolRegistry behaviour.
    Records every call to _run() so tests can assert on it.
    """

    def __init__(
        self,
        name_: str = "spy_tool",
        description_: str = "A spy tool for testing.",
        result: ToolResult | None = None,
        raises: Exception | None = None,
    ) -> None:
        self._name = name_
        self._description = description_
        self._preset_result = result or ToolResult(success=True, output="spy_output")
        self._raises = raises
        self.call_count: int = 0
        self.last_parameters: dict[str, Any] = {}

    @property
    def name(self) -> str:
        return self._name

    @property
    def description(self) -> str:
        return self._description

    def _run(self, parameters: dict[str, Any]) -> ToolResult:
        self.call_count += 1
        self.last_parameters = dict(parameters)
        if self._raises is not None:
            raise self._raises
        return self._preset_result


class AnotherSpyTool(BaseTool):
    """Second distinct tool for multi-tool registry tests."""

    @property
    def name(self) -> str:
        return "another_tool"

    @property
    def description(self) -> str:
        return "A second spy tool."

    def _run(self, parameters: dict[str, Any]) -> ToolResult:
        return ToolResult(success=True, output="another_output")


class NonPortObject:
    """Not a ToolPort — used to test TypeError on bad registration."""
    pass


# ══════════════════════════════════════════════════════════════════════════════
# ToolResult
# ══════════════════════════════════════════════════════════════════════════════

class TestToolResult:
    """ToolResult is a pure data container with two invariants."""

    def test_success_result_shape(self) -> None:
        r = ToolResult(success=True, output=42.0)
        assert r.success is True
        assert r.output == 42.0
        assert r.error == ""
        assert r.tool_name == ""

    def test_failure_result_shape(self) -> None:
        r = ToolResult(success=False, error="something went wrong")
        assert r.success is False
        assert r.output is None
        assert r.error == "something went wrong"

    def test_failed_property_is_inverse_of_success(self) -> None:
        assert ToolResult(success=True).failed is False
        assert ToolResult(success=False).failed is True

    def test_tool_name_defaults_to_empty_string(self) -> None:
        r = ToolResult(success=True, output=1)
        assert r.tool_name == ""

    def test_tool_name_can_be_set(self) -> None:
        r = ToolResult(success=True, output=1, tool_name="calculator")
        assert r.tool_name == "calculator"

    def test_metadata_defaults_to_empty_dict(self) -> None:
        r = ToolResult(success=True)
        assert r.metadata == {}

    def test_metadata_accepts_arbitrary_data(self) -> None:
        r = ToolResult(success=True, metadata={"expression": "1+1", "result": 2})
        assert r.metadata["expression"] == "1+1"

    def test_repr_success(self) -> None:
        r = ToolResult(success=True, output=4.0, tool_name="calculator")
        assert "calculator" in repr(r)
        assert "4.0" in repr(r)

    def test_repr_failure(self) -> None:
        r = ToolResult(success=False, error="bad input", tool_name="calculator")
        assert "calculator" in repr(r)
        assert "bad input" in repr(r)

    def test_output_accepts_any_type(self) -> None:
        for output in [42, 3.14, "text", [1, 2], {"key": "val"}, None]:
            r = ToolResult(success=True, output=output)
            assert r.output == output


# ══════════════════════════════════════════════════════════════════════════════
# ToolPort contract
# ══════════════════════════════════════════════════════════════════════════════

class TestToolPortContract:
    """Any subclass of ToolPort must implement name, description, execute."""

    def test_cannot_instantiate_tool_port_directly(self) -> None:
        with pytest.raises(TypeError):
            ToolPort()  # type: ignore[abstract]

    def test_cannot_instantiate_without_name(self) -> None:
        class NoName(ToolPort):
            @property
            def description(self) -> str:
                return "x"
            def execute(self, parameters: dict[str, Any]) -> ToolResult:
                return ToolResult(success=True)
        with pytest.raises(TypeError):
            NoName()  # type: ignore[abstract]

    def test_cannot_instantiate_without_description(self) -> None:
        class NoDesc(ToolPort):
            @property
            def name(self) -> str:
                return "x"
            def execute(self, parameters: dict[str, Any]) -> ToolResult:
                return ToolResult(success=True)
        with pytest.raises(TypeError):
            NoDesc()  # type: ignore[abstract]

    def test_cannot_instantiate_without_execute(self) -> None:
        class NoExecute(ToolPort):
            @property
            def name(self) -> str:
                return "x"
            @property
            def description(self) -> str:
                return "y"
        with pytest.raises(TypeError):
            NoExecute()  # type: ignore[abstract]

    def test_concrete_tool_port_can_be_instantiated(self) -> None:
        tool = SpyTool()
        assert isinstance(tool, ToolPort)

    def test_spy_tool_satisfies_interface(self) -> None:
        tool = SpyTool()
        assert isinstance(tool.name, str)
        assert isinstance(tool.description, str)
        result = tool.execute({})
        assert isinstance(result, ToolResult)


# ══════════════════════════════════════════════════════════════════════════════
# BaseTool
# ══════════════════════════════════════════════════════════════════════════════

class TestBaseToolNameStamping:
    """execute() must stamp tool_name onto the result unconditionally."""

    def test_tool_name_is_stamped_on_success(self) -> None:
        tool = SpyTool(name_="my_tool")
        result = tool.execute({})
        assert result.tool_name == "my_tool"

    def test_tool_name_is_stamped_on_failure(self) -> None:
        tool = SpyTool(
            name_="my_tool",
            result=ToolResult(success=False, error="boom"),
        )
        result = tool.execute({})
        assert result.tool_name == "my_tool"

    def test_tool_name_overwrites_any_value_set_in_run(self) -> None:
        # Even if _run sets a wrong tool_name, execute() corrects it
        tool = SpyTool(
            name_="correct_name",
            result=ToolResult(success=True, output="x", tool_name="wrong_name"),
        )
        result = tool.execute({})
        assert result.tool_name == "correct_name"


class TestBaseToolLogging:
    """execute() calls _run() and forwards parameters correctly."""

    def test_execute_calls_run_once(self) -> None:
        tool = SpyTool()
        tool.execute({"key": "value"})
        assert tool.call_count == 1

    def test_execute_forwards_parameters_to_run(self) -> None:
        tool = SpyTool()
        tool.execute({"expression": "2+2", "extra": "ignored"})
        assert tool.last_parameters == {"expression": "2+2", "extra": "ignored"}

    def test_execute_returns_run_result(self) -> None:
        preset = ToolResult(success=True, output=99)
        tool = SpyTool(result=preset)
        result = tool.execute({})
        assert result.output == 99

    def test_execute_with_empty_parameters(self) -> None:
        tool = SpyTool()
        result = tool.execute({})
        assert tool.call_count == 1
        assert tool.last_parameters == {}

    def test_cannot_instantiate_base_tool_directly(self) -> None:
        """BaseTool is still abstract — _run is not implemented."""
        with pytest.raises(TypeError):
            BaseTool()  # type: ignore[abstract]


# ══════════════════════════════════════════════════════════════════════════════
# ToolRegistry — registration
# ══════════════════════════════════════════════════════════════════════════════

class TestRegistryRegistration:
    """register() and unregister() lifecycle."""

    def test_empty_registry_has_zero_tools(self) -> None:
        registry = ToolRegistry()
        assert registry.tool_count == 0

    def test_register_adds_tool(self) -> None:
        registry = ToolRegistry()
        registry.register(SpyTool())
        assert registry.tool_count == 1

    def test_register_multiple_tools(self) -> None:
        registry = ToolRegistry()
        registry.register(SpyTool())
        registry.register(AnotherSpyTool())
        assert registry.tool_count == 2

    def test_is_registered_true_after_register(self) -> None:
        registry = ToolRegistry()
        registry.register(SpyTool())
        assert registry.is_registered("spy_tool") is True

    def test_is_registered_false_for_unknown(self) -> None:
        registry = ToolRegistry()
        assert registry.is_registered("nonexistent") is False

    def test_unregister_removes_tool(self) -> None:
        registry = ToolRegistry()
        registry.register(SpyTool())
        registry.unregister("spy_tool")
        assert registry.tool_count == 0
        assert registry.is_registered("spy_tool") is False

    def test_unregister_only_removes_named_tool(self) -> None:
        registry = ToolRegistry()
        registry.register(SpyTool())
        registry.register(AnotherSpyTool())
        registry.unregister("spy_tool")
        assert registry.is_registered("spy_tool") is False
        assert registry.is_registered("another_tool") is True

    def test_unregister_unknown_tool_raises(self) -> None:
        registry = ToolRegistry()
        with pytest.raises(ToolNotFoundError):
            registry.unregister("nonexistent")

    def test_register_non_port_object_raises_type_error(self) -> None:
        registry = ToolRegistry()
        with pytest.raises(TypeError, match="ToolPort"):
            registry.register(NonPortObject())  # type: ignore[arg-type]

    def test_register_reregister_after_unregister_succeeds(self) -> None:
        registry = ToolRegistry()
        registry.register(SpyTool())
        registry.unregister("spy_tool")
        registry.register(SpyTool())       # should not raise
        assert registry.is_registered("spy_tool") is True


# ══════════════════════════════════════════════════════════════════════════════
# ToolRegistry — duplicate handling
# ══════════════════════════════════════════════════════════════════════════════

class TestRegistryDuplicates:
    """Duplicate registration must raise, never silently overwrite."""

    def test_duplicate_name_raises_duplicate_tool_error(self) -> None:
        registry = ToolRegistry()
        registry.register(SpyTool())
        with pytest.raises(DuplicateToolError):
            registry.register(SpyTool())   # same name

    def test_duplicate_error_message_contains_name(self) -> None:
        registry = ToolRegistry()
        registry.register(SpyTool(name_="my_spy"))
        with pytest.raises(DuplicateToolError, match="my_spy"):
            registry.register(SpyTool(name_="my_spy"))

    def test_duplicate_tool_is_inheritor_of_value_error(self) -> None:
        assert issubclass(DuplicateToolError, ValueError)

    def test_different_names_do_not_conflict(self) -> None:
        registry = ToolRegistry()
        registry.register(SpyTool(name_="tool_a"))
        registry.register(SpyTool(name_="tool_b"))   # should not raise
        assert registry.tool_count == 2


# ══════════════════════════════════════════════════════════════════════════════
# ToolRegistry — lookup
# ══════════════════════════════════════════════════════════════════════════════

class TestRegistryLookup:
    """get() / get_or_none() / is_registered() semantics."""

    def test_get_returns_registered_tool(self) -> None:
        registry = ToolRegistry()
        tool = SpyTool()
        registry.register(tool)
        assert registry.get("spy_tool") is tool

    def test_get_unknown_name_raises_tool_not_found(self) -> None:
        registry = ToolRegistry()
        with pytest.raises(ToolNotFoundError):
            registry.get("nonexistent")

    def test_tool_not_found_error_is_inheritor_of_key_error(self) -> None:
        assert issubclass(ToolNotFoundError, KeyError)

    def test_tool_not_found_error_message_contains_name(self) -> None:
        registry = ToolRegistry()
        with pytest.raises(ToolNotFoundError, match="nonexistent"):
            registry.get("nonexistent")

    def test_get_or_none_returns_tool_when_registered(self) -> None:
        registry = ToolRegistry()
        tool = SpyTool()
        registry.register(tool)
        assert registry.get_or_none("spy_tool") is tool

    def test_get_or_none_returns_none_when_not_registered(self) -> None:
        registry = ToolRegistry()
        assert registry.get_or_none("nonexistent") is None

    def test_get_or_none_never_raises(self) -> None:
        registry = ToolRegistry()
        result = registry.get_or_none("anything_at_all")
        assert result is None


# ══════════════════════════════════════════════════════════════════════════════
# ToolRegistry — execution
# ══════════════════════════════════════════════════════════════════════════════

class TestRegistryExecution:
    """execute() is the primary caller API — it must never raise."""

    def test_execute_returns_tool_result(self) -> None:
        registry = ToolRegistry()
        registry.register(SpyTool())
        result = registry.execute("spy_tool", {})
        assert isinstance(result, ToolResult)

    def test_execute_success_path(self) -> None:
        registry = ToolRegistry()
        registry.register(SpyTool(result=ToolResult(success=True, output="ok")))
        result = registry.execute("spy_tool", {})
        assert result.success is True
        assert result.output == "ok"

    def test_execute_failure_path(self) -> None:
        registry = ToolRegistry()
        registry.register(
            SpyTool(result=ToolResult(success=False, error="tool broke"))
        )
        result = registry.execute("spy_tool", {})
        assert result.success is False
        assert "tool broke" in result.error

    def test_execute_unknown_tool_returns_failure_not_raises(self) -> None:
        registry = ToolRegistry()
        result = registry.execute("nonexistent_tool", {})
        assert isinstance(result, ToolResult)
        assert result.success is False
        assert "nonexistent_tool" in result.error

    def test_execute_stamps_tool_name(self) -> None:
        registry = ToolRegistry()
        registry.register(SpyTool(name_="my_spy"))
        result = registry.execute("my_spy", {})
        assert result.tool_name == "my_spy"

    def test_execute_stamps_tool_name_even_on_not_found(self) -> None:
        registry = ToolRegistry()
        result = registry.execute("ghost_tool", {})
        assert result.tool_name == "ghost_tool"

    def test_execute_forwards_parameters_to_tool(self) -> None:
        registry = ToolRegistry()
        spy = SpyTool()
        registry.register(spy)
        registry.execute("spy_tool", {"key": "value"})
        assert spy.last_parameters == {"key": "value"}

    def test_execute_defaults_to_empty_dict_when_none(self) -> None:
        registry = ToolRegistry()
        spy = SpyTool()
        registry.register(spy)
        registry.execute("spy_tool", None)
        assert spy.last_parameters == {}

    def test_execute_calls_tool_once(self) -> None:
        registry = ToolRegistry()
        spy = SpyTool()
        registry.register(spy)
        registry.execute("spy_tool", {})
        registry.execute("spy_tool", {})
        assert spy.call_count == 2

    def test_execute_routes_to_correct_tool_when_multiple_registered(self) -> None:
        registry = ToolRegistry()
        spy = SpyTool(result=ToolResult(success=True, output="spy"))
        another = AnotherSpyTool()
        registry.register(spy)
        registry.register(another)
        result = registry.execute("spy_tool", {})
        assert result.output == "spy"
        result2 = registry.execute("another_tool", {})
        assert result2.output == "another_output"


class TestRegistryAuditLogging:
    """audit.tool_call must be written for every execute() — success or failure."""

    def test_audit_called_on_success(self) -> None:
        registry = ToolRegistry()
        registry.register(SpyTool())
        with patch("paios.tools.registry.audit") as mock_audit:
            registry.execute("spy_tool", {"x": 1})
            mock_audit.tool_call.assert_called_once()
            call_kwargs = mock_audit.tool_call.call_args.kwargs
            assert call_kwargs["tool_name"] == "spy_tool"
            assert call_kwargs["success"] is True

    def test_audit_called_on_not_found(self) -> None:
        registry = ToolRegistry()
        with patch("paios.tools.registry.audit") as mock_audit:
            registry.execute("ghost", {})
            mock_audit.tool_call.assert_called_once()
            call_kwargs = mock_audit.tool_call.call_args.kwargs
            assert call_kwargs["tool_name"] == "ghost"
            assert call_kwargs["success"] is False

    def test_audit_receives_input_parameters(self) -> None:
        registry = ToolRegistry()
        registry.register(SpyTool())
        with patch("paios.tools.registry.audit") as mock_audit:
            registry.execute("spy_tool", {"expression": "1+1"})
            call_kwargs = mock_audit.tool_call.call_args.kwargs
            assert call_kwargs["inputs"] == {"expression": "1+1"}


# ══════════════════════════════════════════════════════════════════════════════
# ToolRegistry — introspection
# ══════════════════════════════════════════════════════════════════════════════

class TestRegistryIntrospection:
    """tool_names / tool_count / list_tools() for agent system prompt building."""

    def test_tool_names_empty_registry(self) -> None:
        registry = ToolRegistry()
        assert registry.tool_names == []

    def test_tool_names_sorted(self) -> None:
        registry = ToolRegistry()
        registry.register(SpyTool(name_="zzz_tool"))
        registry.register(SpyTool(name_="aaa_tool"))
        assert registry.tool_names == ["aaa_tool", "zzz_tool"]

    def test_tool_count_matches_registered_count(self) -> None:
        registry = ToolRegistry()
        assert registry.tool_count == 0
        registry.register(SpyTool())
        assert registry.tool_count == 1
        registry.register(AnotherSpyTool())
        assert registry.tool_count == 2

    def test_list_tools_empty(self) -> None:
        registry = ToolRegistry()
        assert registry.list_tools() == []

    def test_list_tools_returns_name_and_description(self) -> None:
        registry = ToolRegistry()
        registry.register(SpyTool(name_="tool_a", description_="Does A."))
        tools = registry.list_tools()
        assert len(tools) == 1
        assert tools[0]["name"] == "tool_a"
        assert tools[0]["description"] == "Does A."

    def test_list_tools_sorted_by_name(self) -> None:
        registry = ToolRegistry()
        registry.register(SpyTool(name_="zzz"))
        registry.register(SpyTool(name_="aaa"))
        names = [t["name"] for t in registry.list_tools()]
        assert names == ["aaa", "zzz"]

    def test_repr_includes_tool_names(self) -> None:
        registry = ToolRegistry()
        registry.register(SpyTool())
        assert "spy_tool" in repr(registry)


# ══════════════════════════════════════════════════════════════════════════════
# Open/Closed Principle
# ══════════════════════════════════════════════════════════════════════════════

class TestRegistryOpenClosed:
    """Adding new tools must not require changes to ToolRegistry."""

    def test_new_tool_plugs_in_without_registry_changes(self) -> None:
        """
        Verify that a brand-new tool class registered at runtime works
        identically to built-in tools — the registry code is unchanged.
        """
        class FutureTool(BaseTool):
            @property
            def name(self) -> str:
                return "future_tool"
            @property
            def description(self) -> str:
                return "A tool that does not exist yet."
            def _run(self, parameters: dict[str, Any]) -> ToolResult:
                return ToolResult(success=True, output="from the future")

        registry = ToolRegistry()
        registry.register(FutureTool())
        result = registry.execute("future_tool", {})
        assert result.success is True
        assert result.output == "from the future"


# ══════════════════════════════════════════════════════════════════════════════
# CalculatorTool — happy path
# ══════════════════════════════════════════════════════════════════════════════

class TestCalculatorHappyPath:
    """Valid expressions must succeed and return a float."""

    @pytest.fixture
    def calc(self) -> CalculatorTool:
        return CalculatorTool()

    def test_name_is_calculator(self, calc: CalculatorTool) -> None:
        assert calc.name == "calculator"

    def test_description_is_non_empty_string(self, calc: CalculatorTool) -> None:
        assert isinstance(calc.description, str)
        assert len(calc.description) > 0

    def test_addition(self, calc: CalculatorTool) -> None:
        result = calc.execute({"expression": "2 + 2"})
        assert result.success is True
        assert result.output == 4.0

    def test_subtraction(self, calc: CalculatorTool) -> None:
        result = calc.execute({"expression": "10 - 3"})
        assert result.success is True
        assert result.output == 7.0

    def test_multiplication(self, calc: CalculatorTool) -> None:
        result = calc.execute({"expression": "6 * 7"})
        assert result.success is True
        assert result.output == 42.0

    def test_true_division(self, calc: CalculatorTool) -> None:
        result = calc.execute({"expression": "7 / 2"})
        assert result.success is True
        assert result.output == 3.5

    def test_floor_division(self, calc: CalculatorTool) -> None:
        result = calc.execute({"expression": "7 // 2"})
        assert result.success is True
        assert result.output == 3.0

    def test_modulo(self, calc: CalculatorTool) -> None:
        result = calc.execute({"expression": "10 % 3"})
        assert result.success is True
        assert result.output == 1.0

    def test_exponentiation(self, calc: CalculatorTool) -> None:
        result = calc.execute({"expression": "2 ** 10"})
        assert result.success is True
        assert result.output == 1024.0

    def test_output_is_always_float(self, calc: CalculatorTool) -> None:
        result = calc.execute({"expression": "4"})
        assert isinstance(result.output, float)

    def test_unary_negative(self, calc: CalculatorTool) -> None:
        result = calc.execute({"expression": "-5"})
        assert result.success is True
        assert result.output == -5.0

    def test_unary_positive(self, calc: CalculatorTool) -> None:
        result = calc.execute({"expression": "+5"})
        assert result.success is True
        assert result.output == 5.0

    def test_float_literal(self, calc: CalculatorTool) -> None:
        result = calc.execute({"expression": "3.14"})
        assert result.success is True
        assert abs(result.output - 3.14) < 1e-9

    def test_chained_operations(self, calc: CalculatorTool) -> None:
        result = calc.execute({"expression": "1 + 2 + 3 + 4"})
        assert result.success is True
        assert result.output == 10.0

    def test_whitespace_is_stripped(self, calc: CalculatorTool) -> None:
        result = calc.execute({"expression": "  2 + 2  "})
        assert result.success is True
        assert result.output == 4.0


class TestCalculatorPrecedence:
    """Operator precedence and parentheses must be respected."""

    @pytest.fixture
    def calc(self) -> CalculatorTool:
        return CalculatorTool()

    def test_multiplication_before_addition(self, calc: CalculatorTool) -> None:
        result = calc.execute({"expression": "2 + 3 * 4"})
        assert result.output == 14.0

    def test_parentheses_override_precedence(self, calc: CalculatorTool) -> None:
        result = calc.execute({"expression": "(2 + 3) * 4"})
        assert result.output == 20.0

    def test_nested_parentheses(self, calc: CalculatorTool) -> None:
        result = calc.execute({"expression": "((2 + 3) * (4 - 1)) / 5"})
        assert result.output == 3.0

    def test_exponent_is_right_associative(self, calc: CalculatorTool) -> None:
        # 2 ** (3 ** 2) = 2 ** 9 = 512, not (2 ** 3) ** 2 = 64
        result = calc.execute({"expression": "2 ** 3 ** 2"})
        assert result.output == 512.0

    def test_complex_expression(self, calc: CalculatorTool) -> None:
        result = calc.execute({"expression": "(3.5 * 2) / 7 + 1"})
        assert abs(result.output - 2.0) < 1e-9


# ══════════════════════════════════════════════════════════════════════════════
# CalculatorTool — division by zero
# ══════════════════════════════════════════════════════════════════════════════

class TestCalculatorDivisionByZero:
    """All division-by-zero cases must return failure, not raise."""

    @pytest.fixture
    def calc(self) -> CalculatorTool:
        return CalculatorTool()

    def test_true_division_by_zero(self, calc: CalculatorTool) -> None:
        result = calc.execute({"expression": "1 / 0"})
        assert result.success is False
        assert "zero" in result.error.lower()

    def test_floor_division_by_zero(self, calc: CalculatorTool) -> None:
        result = calc.execute({"expression": "5 // 0"})
        assert result.success is False
        assert "zero" in result.error.lower()

    def test_modulo_by_zero(self, calc: CalculatorTool) -> None:
        result = calc.execute({"expression": "10 % 0"})
        assert result.success is False
        assert "zero" in result.error.lower()

    def test_division_by_zero_does_not_raise(self, calc: CalculatorTool) -> None:
        """Ensure no exception leaks from execute()."""
        try:
            calc.execute({"expression": "1 / 0"})
        except ZeroDivisionError:
            pytest.fail("execute() must not raise ZeroDivisionError")


# ══════════════════════════════════════════════════════════════════════════════
# CalculatorTool — invalid input
# ══════════════════════════════════════════════════════════════════════════════

class TestCalculatorInvalidInput:
    """Non-arithmetic input must be rejected cleanly."""

    @pytest.fixture
    def calc(self) -> CalculatorTool:
        return CalculatorTool()

    def test_empty_string_fails(self, calc: CalculatorTool) -> None:
        result = calc.execute({"expression": ""})
        assert result.success is False
        assert "empty" in result.error.lower()

    def test_whitespace_only_fails(self, calc: CalculatorTool) -> None:
        result = calc.execute({"expression": "   "})
        assert result.success is False
        assert "empty" in result.error.lower()

    def test_missing_expression_key_fails(self, calc: CalculatorTool) -> None:
        result = calc.execute({})
        assert result.success is False
        assert "empty" in result.error.lower()

    def test_non_string_expression_fails(self, calc: CalculatorTool) -> None:
        result = calc.execute({"expression": 42})
        assert result.success is False
        assert "string" in result.error.lower()

    def test_none_expression_fails(self, calc: CalculatorTool) -> None:
        result = calc.execute({"expression": None})
        assert result.success is False

    def test_too_long_expression_fails(self, calc: CalculatorTool) -> None:
        long_expr = "1 + " * 200 + "1"  # well over 500 chars
        result = calc.execute({"expression": long_expr})
        assert result.success is False
        assert "long" in result.error.lower() or "500" in result.error

    def test_unknown_extra_parameters_are_ignored(self, calc: CalculatorTool) -> None:
        result = calc.execute({
            "expression": "2 + 2",
            "ignore_me": "please",
            "also_me": 999,
        })
        assert result.success is True
        assert result.output == 4.0


# ══════════════════════════════════════════════════════════════════════════════
# CalculatorTool — syntax errors
# ══════════════════════════════════════════════════════════════════════════════

class TestCalculatorSyntaxErrors:
    """Malformed expressions must return failure with a helpful message."""

    @pytest.fixture
    def calc(self) -> CalculatorTool:
        return CalculatorTool()

    def test_bare_operator_fails(self, calc: CalculatorTool) -> None:
        result = calc.execute({"expression": "+"})
        assert result.success is False

    def test_double_operator_fails(self, calc: CalculatorTool) -> None:
        result = calc.execute({"expression": "2 ++ 2"})
        assert result.success is False

    def test_unclosed_parenthesis_fails(self, calc: CalculatorTool) -> None:
        result = calc.execute({"expression": "(2 + 3"})
        assert result.success is False

    def test_trailing_operator_fails(self, calc: CalculatorTool) -> None:
        result = calc.execute({"expression": "2 + "})
        assert result.success is False

    def test_plain_text_fails(self, calc: CalculatorTool) -> None:
        result = calc.execute({"expression": "not a number"})
        assert result.success is False


# ══════════════════════════════════════════════════════════════════════════════
# CalculatorTool — security: eval injection attempts
# ══════════════════════════════════════════════════════════════════════════════

class TestCalculatorSecurity:
    """
    Every expression that could execute code must be rejected.

    These are not exotic edge cases — they are known eval() attack
    vectors. The AST whitelist must reject ALL of them.
    """

    @pytest.fixture
    def calc(self) -> CalculatorTool:
        return CalculatorTool()

    def test_rejects_function_call(self, calc: CalculatorTool) -> None:
        result = calc.execute({"expression": "abs(-5)"})
        assert result.success is False

    def test_rejects_import_via_builtin(self, calc: CalculatorTool) -> None:
        result = calc.execute({"expression": "__import__('os')"})
        assert result.success is False

    def test_rejects_variable_name(self, calc: CalculatorTool) -> None:
        result = calc.execute({"expression": "x + 1"})
        assert result.success is False

    def test_rejects_attribute_access(self, calc: CalculatorTool) -> None:
        result = calc.execute({"expression": "os.getcwd()"})
        assert result.success is False

    def test_rejects_string_literal(self, calc: CalculatorTool) -> None:
        result = calc.execute({"expression": "'hello'"})
        assert result.success is False

    def test_rejects_list_literal(self, calc: CalculatorTool) -> None:
        result = calc.execute({"expression": "[1, 2, 3]"})
        assert result.success is False

    def test_rejects_boolean_literal(self, calc: CalculatorTool) -> None:
        # True and False are bool subclasses of int; we must reject them
        result = calc.execute({"expression": "True"})
        assert result.success is False

    def test_rejects_comparison_operator(self, calc: CalculatorTool) -> None:
        result = calc.execute({"expression": "1 == 1"})
        assert result.success is False

    def test_rejects_walrus_operator(self, calc: CalculatorTool) -> None:
        result = calc.execute({"expression": "(x := 5)"})
        assert result.success is False

    def test_rejects_lambda(self, calc: CalculatorTool) -> None:
        result = calc.execute({"expression": "lambda: 42"})
        assert result.success is False

    def test_rejects_bitwise_and(self, calc: CalculatorTool) -> None:
        result = calc.execute({"expression": "5 & 3"})
        assert result.success is False

    def test_rejects_bitwise_or(self, calc: CalculatorTool) -> None:
        result = calc.execute({"expression": "5 | 3"})
        assert result.success is False

    def test_rejects_left_shift(self, calc: CalculatorTool) -> None:
        result = calc.execute({"expression": "1 << 4"})
        assert result.success is False

    def test_security_attacks_never_raise(self, calc: CalculatorTool) -> None:
        """None of these must propagate an exception."""
        attacks = [
            "__import__('os').system('echo bad')",
            "open('/etc/passwd').read()",
            "exec('print(1)')",
            "().__class__.__bases__[0].__subclasses__()",
        ]
        for attack in attacks:
            try:
                result = calc.execute({"expression": attack})
                assert result.success is False, f"Attack was not rejected: {attack!r}"
            except Exception as exc:
                pytest.fail(f"Attack raised an exception: {attack!r} → {exc}")


# ══════════════════════════════════════════════════════════════════════════════
# CalculatorTool — edge cases
# ══════════════════════════════════════════════════════════════════════════════

class TestCalculatorEdgeCases:
    """Boundary values, precision, and unusual but valid inputs."""

    @pytest.fixture
    def calc(self) -> CalculatorTool:
        return CalculatorTool()

    def test_zero(self, calc: CalculatorTool) -> None:
        result = calc.execute({"expression": "0"})
        assert result.success is True
        assert result.output == 0.0

    def test_negative_result(self, calc: CalculatorTool) -> None:
        result = calc.execute({"expression": "3 - 10"})
        assert result.success is True
        assert result.output == -7.0

    def test_large_numbers(self, calc: CalculatorTool) -> None:
        result = calc.execute({"expression": "1000000 * 1000000"})
        assert result.success is True
        assert result.output == 1e12

    def test_fractional_result(self, calc: CalculatorTool) -> None:
        result = calc.execute({"expression": "1 / 3"})
        assert result.success is True
        assert abs(result.output - 0.3333333333333333) < 1e-10

    def test_double_unary_minus(self, calc: CalculatorTool) -> None:
        result = calc.execute({"expression": "--5"})
        assert result.success is True
        assert result.output == 5.0

    def test_unary_minus_before_expression(self, calc: CalculatorTool) -> None:
        result = calc.execute({"expression": "-(3 + 2)"})
        assert result.success is True
        assert result.output == -5.0

    def test_metadata_contains_expression(self, calc: CalculatorTool) -> None:
        result = calc.execute({"expression": "2 + 2"})
        assert result.metadata.get("expression") == "2 + 2"

    def test_metadata_on_failure_contains_expression(self, calc: CalculatorTool) -> None:
        result = calc.execute({"expression": "x + 1"})
        assert result.success is False
        assert "expression" in result.metadata


class TestCalculatorNonFinite:
    """Non-finite results (inf, nan) must be treated as failures."""

    @pytest.fixture
    def calc(self) -> CalculatorTool:
        return CalculatorTool()

    def test_overflow_large_power_returns_failure(self, calc: CalculatorTool) -> None:
        # 2 ** 10000 is a huge integer but ** with floats can overflow
        result = calc.execute({"expression": "2.0 ** 100000"})
        # Either OverflowError (caught → failure) or non-finite check
        assert result.success is False

    def test_zero_to_negative_power_returns_failure(self, calc: CalculatorTool) -> None:
        # 0 ** -1 → inf in Python
        result = calc.execute({"expression": "0.0 ** -1"})
        assert result.success is False


# ══════════════════════════════════════════════════════════════════════════════
# CalculatorTool integration with ToolRegistry
# ══════════════════════════════════════════════════════════════════════════════

class TestCalculatorRegistration:
    """CalculatorTool plugs into ToolRegistry without any special casing."""

    def test_calculator_registers_under_its_own_name(self) -> None:
        registry = ToolRegistry()
        registry.register(CalculatorTool())
        assert registry.is_registered("calculator") is True

    def test_calculator_executes_through_registry(self) -> None:
        registry = ToolRegistry()
        registry.register(CalculatorTool())
        result = registry.execute("calculator", {"expression": "6 * 7"})
        assert result.success is True
        assert result.output == 42.0

    def test_calculator_failure_through_registry(self) -> None:
        registry = ToolRegistry()
        registry.register(CalculatorTool())
        result = registry.execute("calculator", {"expression": "1 / 0"})
        assert result.success is False
        assert "zero" in result.error.lower()

    def test_calculator_appears_in_list_tools(self) -> None:
        registry = ToolRegistry()
        registry.register(CalculatorTool())
        tools = registry.list_tools()
        names = [t["name"] for t in tools]
        assert "calculator" in names

    def test_calculator_cannot_be_registered_twice(self) -> None:
        registry = ToolRegistry()
        registry.register(CalculatorTool())
        with pytest.raises(DuplicateToolError):
            registry.register(CalculatorTool())

    def test_registry_stamps_tool_name_on_calculator_result(self) -> None:
        registry = ToolRegistry()
        registry.register(CalculatorTool())
        result = registry.execute("calculator", {"expression": "1 + 1"})
        assert result.tool_name == "calculator"
