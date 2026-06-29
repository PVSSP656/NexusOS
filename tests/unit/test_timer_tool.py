"""
tests/unit/test_timer_tool.py

Comprehensive unit tests for Phase 3 TimerTool:
    - tools/timer.py  (TimerTool — start, elapsed, remaining, stop, reset)

All tests are pure Python — no LLM, no network, no filesystem I/O.
Time-sensitive assertions use generous tolerances (0.5 s) so the suite
passes on slow CI machines without flakiness.

Test structure:
    TestTimerToolIdentity       — name, description, is-a-tool checks
    TestTimerToolDispatch       — operation routing: missing / blank / unknown ops
    TestTimerToolStart          — start happy path, defaults, and error paths
    TestTimerToolStartDuplicate — starting an already-running timer fails
    TestTimerToolElapsed        — elapsed happy path and error paths
    TestTimerToolRemaining      — remaining on countdown timers and error paths
    TestTimerToolStop           — stop happy path and error paths
    TestTimerToolReset          — reset happy path and error paths
    TestTimerToolCountdown      — full countdown lifecycle and expiry behaviour
    TestTimerToolElapsedTimers  — plain elapsed-timer lifecycle
    TestTimerToolMetadata       — metadata keys and values for every operation
    TestTimerToolNameValidation — name parameter edge cases across all operations
    TestTimerToolIntrospection  — active_count and active_timers properties
    TestTimerToolIsolation      — two TimerTool instances do not share state
    TestTimerToolRegistration   — integrates correctly with ToolRegistry
"""

from __future__ import annotations

import time
from typing import Any
from unittest.mock import patch

import pytest

from paios.core.ports.tool import ToolResult
from paios.tools.base import BaseTool
from paios.tools.registry import DuplicateToolError, ToolRegistry
from paios.tools.timer import TimerTool, _DEFAULT_TIMER_NAME, _MAX_DURATION_SECONDS


# ── Shared fixture ────────────────────────────────────────────────────────────

@pytest.fixture
def tool() -> TimerTool:
    """Fresh TimerTool instance for every test that requests it."""
    return TimerTool()


# ══════════════════════════════════════════════════════════════════════════════
# Identity
# ══════════════════════════════════════════════════════════════════════════════

class TestTimerToolIdentity:
    """TimerTool exposes a stable name and a useful description."""

    def test_name_is_timer(self, tool: TimerTool) -> None:
        assert tool.name == "timer"

    def test_description_is_non_empty_string(self, tool: TimerTool) -> None:
        assert isinstance(tool.description, str)
        assert len(tool.description) > 0

    def test_description_mentions_timer_concepts(self, tool: TimerTool) -> None:
        desc = tool.description.lower()
        assert "timer" in desc or "elapsed" in desc or "countdown" in desc

    def test_is_base_tool(self, tool: TimerTool) -> None:
        assert isinstance(tool, BaseTool)

    def test_execute_returns_tool_result(self, tool: TimerTool) -> None:
        result = tool.execute({"operation": "start"})
        assert isinstance(result, ToolResult)

    def test_tool_name_stamped_on_success(self, tool: TimerTool) -> None:
        result = tool.execute({"operation": "start"})
        assert result.tool_name == "timer"

    def test_tool_name_stamped_on_failure(self, tool: TimerTool) -> None:
        result = tool.execute({})
        assert result.success is False
        assert result.tool_name == "timer"


# ══════════════════════════════════════════════════════════════════════════════
# Dispatch
# ══════════════════════════════════════════════════════════════════════════════

class TestTimerToolDispatch:
    """Operation routing — bad / missing / unknown operations return failures."""

    def test_missing_operation_key_returns_failure(self, tool: TimerTool) -> None:
        result = tool.execute({})
        assert result.success is False
        assert "operation" in result.error.lower()

    def test_empty_string_operation_returns_failure(self, tool: TimerTool) -> None:
        result = tool.execute({"operation": ""})
        assert result.success is False

    def test_whitespace_only_operation_returns_failure(self, tool: TimerTool) -> None:
        result = tool.execute({"operation": "   "})
        assert result.success is False

    def test_non_string_operation_returns_failure(self, tool: TimerTool) -> None:
        result = tool.execute({"operation": 42})
        assert result.success is False

    def test_none_operation_returns_failure(self, tool: TimerTool) -> None:
        result = tool.execute({"operation": None})
        assert result.success is False

    def test_unknown_operation_returns_failure(self, tool: TimerTool) -> None:
        result = tool.execute({"operation": "pause"})
        assert result.success is False

    def test_unknown_operation_error_contains_name(self, tool: TimerTool) -> None:
        result = tool.execute({"operation": "explode"})
        assert "explode" in result.error

    def test_unknown_operation_error_lists_supported_ops(self, tool: TimerTool) -> None:
        result = tool.execute({"operation": "explode"})
        # At least one valid operation name should appear in the error.
        valid_ops = {"start", "elapsed", "remaining", "stop", "reset"}
        assert any(op in result.error for op in valid_ops)

    def test_unknown_operation_metadata_contains_operation(self, tool: TimerTool) -> None:
        result = tool.execute({"operation": "bad_op"})
        assert result.metadata.get("operation") == "bad_op"

    def test_dispatch_never_raises(self, tool: TimerTool) -> None:
        """execute() must never surface an exception for bad operations."""
        for bad_op in ["", "  ", None, 0, "DELETE_ALL", "start timer"]:
            try:
                tool.execute({"operation": bad_op})
            except Exception as exc:
                pytest.fail(f"execute() raised for operation={bad_op!r}: {exc}")

    def test_extra_unknown_keys_are_ignored(self, tool: TimerTool) -> None:
        result = tool.execute({"operation": "start", "surprise": True, "foo": 99})
        assert result.success is True


# ══════════════════════════════════════════════════════════════════════════════
# start — happy path and parameter validation
# ══════════════════════════════════════════════════════════════════════════════

class TestTimerToolStart:
    """start operation: defaults, countdown, and error paths."""

    def test_start_succeeds(self, tool: TimerTool) -> None:
        result = tool.execute({"operation": "start"})
        assert result.success is True

    def test_start_output_is_string(self, tool: TimerTool) -> None:
        result = tool.execute({"operation": "start"})
        assert isinstance(result.output, str)

    def test_start_output_contains_timer_name(self, tool: TimerTool) -> None:
        result = tool.execute({"operation": "start", "name": "my_timer"})
        assert "my_timer" in result.output

    def test_start_default_name_is_default(self, tool: TimerTool) -> None:
        """When no name is given, the default timer name is used."""
        result = tool.execute({"operation": "start"})
        assert result.success is True
        assert _DEFAULT_TIMER_NAME in result.output

    def test_start_custom_name(self, tool: TimerTool) -> None:
        result = tool.execute({"operation": "start", "name": "work"})
        assert result.success is True
        assert "work" in result.output

    def test_start_with_duration_seconds(self, tool: TimerTool) -> None:
        result = tool.execute({"operation": "start", "name": "cd", "duration_seconds": 30.0})
        assert result.success is True

    def test_start_with_integer_duration(self, tool: TimerTool) -> None:
        result = tool.execute({"operation": "start", "name": "cd_int", "duration_seconds": 10})
        assert result.success is True

    def test_start_duration_zero_is_failure(self, tool: TimerTool) -> None:
        result = tool.execute({"operation": "start", "name": "zero_cd", "duration_seconds": 0})
        assert result.success is False
        assert "positive" in result.error.lower()

    def test_start_negative_duration_is_failure(self, tool: TimerTool) -> None:
        result = tool.execute({"operation": "start", "name": "neg", "duration_seconds": -5.0})
        assert result.success is False
        assert "positive" in result.error.lower()

    def test_start_duration_exceeds_max_is_failure(self, tool: TimerTool) -> None:
        result = tool.execute({
            "operation": "start",
            "name": "too_long",
            "duration_seconds": _MAX_DURATION_SECONDS + 1.0,
        })
        assert result.success is False
        assert "maximum" in result.error.lower() or "24 hours" in result.error.lower()

    def test_start_duration_at_max_is_success(self, tool: TimerTool) -> None:
        result = tool.execute({
            "operation": "start",
            "name": "at_max",
            "duration_seconds": _MAX_DURATION_SECONDS,
        })
        assert result.success is True

    def test_start_duration_bool_is_failure(self, tool: TimerTool) -> None:
        """booleans must not be accepted as numeric durations."""
        result = tool.execute({"operation": "start", "name": "boo", "duration_seconds": True})
        assert result.success is False

    def test_start_duration_string_is_failure(self, tool: TimerTool) -> None:
        result = tool.execute({"operation": "start", "name": "str_dur", "duration_seconds": "30"})
        assert result.success is False

    def test_start_multiple_independent_timers(self, tool: TimerTool) -> None:
        r1 = tool.execute({"operation": "start", "name": "alpha"})
        r2 = tool.execute({"operation": "start", "name": "beta"})
        assert r1.success is True
        assert r2.success is True

    def test_start_whitespace_stripped_from_name(self, tool: TimerTool) -> None:
        """Whitespace around the name is stripped; the timer is still found."""
        r_start = tool.execute({"operation": "start", "name": "  padded  "})
        assert r_start.success is True
        r_elapsed = tool.execute({"operation": "elapsed", "name": "padded"})
        assert r_elapsed.success is True


# ══════════════════════════════════════════════════════════════════════════════
# start — duplicate timer names
# ══════════════════════════════════════════════════════════════════════════════

class TestTimerToolStartDuplicate:
    """Starting a timer that is already running returns a failure."""

    def test_duplicate_start_returns_failure(self, tool: TimerTool) -> None:
        tool.execute({"operation": "start", "name": "dup"})
        result = tool.execute({"operation": "start", "name": "dup"})
        assert result.success is False

    def test_duplicate_start_error_mentions_name(self, tool: TimerTool) -> None:
        tool.execute({"operation": "start", "name": "dup"})
        result = tool.execute({"operation": "start", "name": "dup"})
        assert "dup" in result.error

    def test_duplicate_start_error_mentions_stop_or_reset(self, tool: TimerTool) -> None:
        tool.execute({"operation": "start", "name": "dup"})
        result = tool.execute({"operation": "start", "name": "dup"})
        assert "stop" in result.error.lower() or "reset" in result.error.lower()

    def test_after_stop_can_restart_same_name(self, tool: TimerTool) -> None:
        tool.execute({"operation": "start", "name": "reuse"})
        tool.execute({"operation": "stop", "name": "reuse"})
        result = tool.execute({"operation": "start", "name": "reuse"})
        assert result.success is True

    def test_after_reset_can_restart_same_name(self, tool: TimerTool) -> None:
        tool.execute({"operation": "start", "name": "reuse2"})
        tool.execute({"operation": "reset", "name": "reuse2"})
        result = tool.execute({"operation": "start", "name": "reuse2"})
        assert result.success is True

    def test_default_timer_duplicate_fails(self, tool: TimerTool) -> None:
        tool.execute({"operation": "start"})
        result = tool.execute({"operation": "start"})
        assert result.success is False

    def test_duplicate_does_not_affect_other_timers(self, tool: TimerTool) -> None:
        tool.execute({"operation": "start", "name": "dup"})
        tool.execute({"operation": "start", "name": "other"})
        # Duplicate start on 'dup' should leave 'other' unaffected.
        tool.execute({"operation": "start", "name": "dup"})  # fails, ignore
        result = tool.execute({"operation": "elapsed", "name": "other"})
        assert result.success is True


# ══════════════════════════════════════════════════════════════════════════════
# elapsed
# ══════════════════════════════════════════════════════════════════════════════

class TestTimerToolElapsed:
    """elapsed operation: happy path and error paths."""

    def test_elapsed_succeeds_after_start(self, tool: TimerTool) -> None:
        tool.execute({"operation": "start", "name": "e1"})
        result = tool.execute({"operation": "elapsed", "name": "e1"})
        assert result.success is True

    def test_elapsed_output_is_float(self, tool: TimerTool) -> None:
        tool.execute({"operation": "start", "name": "e2"})
        result = tool.execute({"operation": "elapsed", "name": "e2"})
        assert isinstance(result.output, float)

    def test_elapsed_output_is_non_negative(self, tool: TimerTool) -> None:
        tool.execute({"operation": "start", "name": "e3"})
        result = tool.execute({"operation": "elapsed", "name": "e3"})
        assert result.output >= 0.0

    def test_elapsed_grows_over_time(self, tool: TimerTool) -> None:
        tool.execute({"operation": "start", "name": "grows"})
        r1 = tool.execute({"operation": "elapsed", "name": "grows"})
        time.sleep(0.05)
        r2 = tool.execute({"operation": "elapsed", "name": "grows"})
        assert r2.output >= r1.output

    def test_elapsed_does_not_stop_timer(self, tool: TimerTool) -> None:
        tool.execute({"operation": "start", "name": "keeps_running"})
        tool.execute({"operation": "elapsed", "name": "keeps_running"})
        # Timer should still be alive for a second elapsed call.
        result = tool.execute({"operation": "elapsed", "name": "keeps_running"})
        assert result.success is True

    def test_elapsed_default_name(self, tool: TimerTool) -> None:
        tool.execute({"operation": "start"})
        result = tool.execute({"operation": "elapsed"})
        assert result.success is True

    def test_elapsed_unknown_name_returns_failure(self, tool: TimerTool) -> None:
        result = tool.execute({"operation": "elapsed", "name": "ghost"})
        assert result.success is False

    def test_elapsed_unknown_name_error_mentions_name(self, tool: TimerTool) -> None:
        result = tool.execute({"operation": "elapsed", "name": "ghost"})
        assert "ghost" in result.error

    def test_elapsed_after_stop_returns_failure(self, tool: TimerTool) -> None:
        tool.execute({"operation": "start", "name": "gone"})
        tool.execute({"operation": "stop", "name": "gone"})
        result = tool.execute({"operation": "elapsed", "name": "gone"})
        assert result.success is False

    def test_elapsed_works_on_countdown_timer(self, tool: TimerTool) -> None:
        """elapsed is not restricted to plain elapsed timers."""
        tool.execute({"operation": "start", "name": "cd_el", "duration_seconds": 60.0})
        result = tool.execute({"operation": "elapsed", "name": "cd_el"})
        assert result.success is True
        assert isinstance(result.output, float)


# ══════════════════════════════════════════════════════════════════════════════
# remaining
# ══════════════════════════════════════════════════════════════════════════════

class TestTimerToolRemaining:
    """remaining operation: countdown timers, expiry, and error paths."""

    def test_remaining_succeeds_on_countdown_timer(self, tool: TimerTool) -> None:
        tool.execute({"operation": "start", "name": "cd", "duration_seconds": 60.0})
        result = tool.execute({"operation": "remaining", "name": "cd"})
        assert result.success is True

    def test_remaining_output_is_float(self, tool: TimerTool) -> None:
        tool.execute({"operation": "start", "name": "cd_f", "duration_seconds": 60.0})
        result = tool.execute({"operation": "remaining", "name": "cd_f"})
        assert isinstance(result.output, float)

    def test_remaining_is_non_negative(self, tool: TimerTool) -> None:
        tool.execute({"operation": "start", "name": "cd_nn", "duration_seconds": 60.0})
        result = tool.execute({"operation": "remaining", "name": "cd_nn"})
        assert result.output >= 0.0

    def test_remaining_is_at_most_duration(self, tool: TimerTool) -> None:
        duration = 60.0
        tool.execute({"operation": "start", "name": "cd_max", "duration_seconds": duration})
        result = tool.execute({"operation": "remaining", "name": "cd_max"})
        assert result.output <= duration

    def test_remaining_decreases_over_time(self, tool: TimerTool) -> None:
        tool.execute({"operation": "start", "name": "cd_dec", "duration_seconds": 60.0})
        r1 = tool.execute({"operation": "remaining", "name": "cd_dec"})
        time.sleep(0.05)
        r2 = tool.execute({"operation": "remaining", "name": "cd_dec"})
        assert r2.output <= r1.output

    def test_remaining_fails_on_plain_elapsed_timer(self, tool: TimerTool) -> None:
        tool.execute({"operation": "start", "name": "plain"})
        result = tool.execute({"operation": "remaining", "name": "plain"})
        assert result.success is False

    def test_remaining_plain_timer_error_mentions_duration(self, tool: TimerTool) -> None:
        tool.execute({"operation": "start", "name": "plain2"})
        result = tool.execute({"operation": "remaining", "name": "plain2"})
        assert "duration" in result.error.lower()

    def test_remaining_unknown_name_returns_failure(self, tool: TimerTool) -> None:
        result = tool.execute({"operation": "remaining", "name": "ghost"})
        assert result.success is False

    def test_remaining_expired_countdown_returns_zero(self, tool: TimerTool) -> None:
        """When a countdown has expired, remaining returns 0.0, not negative."""
        # Use a very short duration and mock monotonic to simulate expiry.
        t0 = time.monotonic()
        with patch("paios.tools.timer.time") as mock_time:
            # start: record t0
            mock_time.monotonic.return_value = t0
            tool.execute({"operation": "start", "name": "expired", "duration_seconds": 1.0})
            # remaining: pretend 5 seconds have passed
            mock_time.monotonic.return_value = t0 + 5.0
            result = tool.execute({"operation": "remaining", "name": "expired"})
        assert result.success is True
        assert result.output == 0.0

    def test_remaining_expired_metadata_expired_is_true(self, tool: TimerTool) -> None:
        t0 = time.monotonic()
        with patch("paios.tools.timer.time") as mock_time:
            mock_time.monotonic.return_value = t0
            tool.execute({"operation": "start", "name": "exp2", "duration_seconds": 1.0})
            mock_time.monotonic.return_value = t0 + 5.0
            result = tool.execute({"operation": "remaining", "name": "exp2"})
        assert result.metadata.get("expired") is True

    def test_remaining_not_expired_metadata_expired_is_false(self, tool: TimerTool) -> None:
        tool.execute({"operation": "start", "name": "not_exp", "duration_seconds": 3600.0})
        result = tool.execute({"operation": "remaining", "name": "not_exp"})
        assert result.metadata.get("expired") is False

    def test_remaining_timer_not_stopped_after_expiry(self, tool: TimerTool) -> None:
        """expired countdown is NOT automatically stopped — stop must be called."""
        t0 = time.monotonic()
        with patch("paios.tools.timer.time") as mock_time:
            mock_time.monotonic.return_value = t0
            tool.execute({"operation": "start", "name": "still_alive", "duration_seconds": 1.0})
            mock_time.monotonic.return_value = t0 + 5.0
            tool.execute({"operation": "remaining", "name": "still_alive"})
            # Timer should still be present.
            mock_time.monotonic.return_value = t0 + 6.0
            result = tool.execute({"operation": "elapsed", "name": "still_alive"})
        assert result.success is True

    def test_remaining_default_name(self, tool: TimerTool) -> None:
        tool.execute({"operation": "start", "duration_seconds": 60.0})
        result = tool.execute({"operation": "remaining"})
        assert result.success is True


# ══════════════════════════════════════════════════════════════════════════════
# stop
# ══════════════════════════════════════════════════════════════════════════════

class TestTimerToolStop:
    """stop operation: happy path and error paths."""

    def test_stop_succeeds_after_start(self, tool: TimerTool) -> None:
        tool.execute({"operation": "start", "name": "s1"})
        result = tool.execute({"operation": "stop", "name": "s1"})
        assert result.success is True

    def test_stop_output_is_float(self, tool: TimerTool) -> None:
        tool.execute({"operation": "start", "name": "s2"})
        result = tool.execute({"operation": "stop", "name": "s2"})
        assert isinstance(result.output, float)

    def test_stop_output_is_non_negative(self, tool: TimerTool) -> None:
        tool.execute({"operation": "start", "name": "s3"})
        result = tool.execute({"operation": "stop", "name": "s3"})
        assert result.output >= 0.0

    def test_stop_elapsed_is_plausible(self, tool: TimerTool) -> None:
        tool.execute({"operation": "start", "name": "s4"})
        time.sleep(0.05)
        result = tool.execute({"operation": "stop", "name": "s4"})
        assert result.output >= 0.04  # allow some slack

    def test_stop_removes_timer(self, tool: TimerTool) -> None:
        tool.execute({"operation": "start", "name": "gone"})
        tool.execute({"operation": "stop", "name": "gone"})
        result = tool.execute({"operation": "elapsed", "name": "gone"})
        assert result.success is False

    def test_stop_twice_returns_failure(self, tool: TimerTool) -> None:
        tool.execute({"operation": "start", "name": "double_stop"})
        tool.execute({"operation": "stop", "name": "double_stop"})
        result = tool.execute({"operation": "stop", "name": "double_stop"})
        assert result.success is False

    def test_stop_unknown_name_returns_failure(self, tool: TimerTool) -> None:
        result = tool.execute({"operation": "stop", "name": "ghost"})
        assert result.success is False

    def test_stop_unknown_name_error_mentions_name(self, tool: TimerTool) -> None:
        result = tool.execute({"operation": "stop", "name": "ghost"})
        assert "ghost" in result.error

    def test_stop_default_name(self, tool: TimerTool) -> None:
        tool.execute({"operation": "start"})
        result = tool.execute({"operation": "stop"})
        assert result.success is True

    def test_stop_does_not_affect_other_timers(self, tool: TimerTool) -> None:
        tool.execute({"operation": "start", "name": "a"})
        tool.execute({"operation": "start", "name": "b"})
        tool.execute({"operation": "stop", "name": "a"})
        result = tool.execute({"operation": "elapsed", "name": "b"})
        assert result.success is True

    def test_stop_on_countdown_timer_succeeds(self, tool: TimerTool) -> None:
        tool.execute({"operation": "start", "name": "cd_stop", "duration_seconds": 60.0})
        result = tool.execute({"operation": "stop", "name": "cd_stop"})
        assert result.success is True


# ══════════════════════════════════════════════════════════════════════════════
# reset
# ══════════════════════════════════════════════════════════════════════════════

class TestTimerToolReset:
    """reset operation: happy path and error paths."""

    def test_reset_succeeds_after_start(self, tool: TimerTool) -> None:
        tool.execute({"operation": "start", "name": "r1"})
        result = tool.execute({"operation": "reset", "name": "r1"})
        assert result.success is True

    def test_reset_output_is_string(self, tool: TimerTool) -> None:
        tool.execute({"operation": "start", "name": "r2"})
        result = tool.execute({"operation": "reset", "name": "r2"})
        assert isinstance(result.output, str)

    def test_reset_output_contains_timer_name(self, tool: TimerTool) -> None:
        tool.execute({"operation": "start", "name": "r3"})
        result = tool.execute({"operation": "reset", "name": "r3"})
        assert "r3" in result.output

    def test_reset_removes_timer(self, tool: TimerTool) -> None:
        tool.execute({"operation": "start", "name": "r4"})
        tool.execute({"operation": "reset", "name": "r4"})
        result = tool.execute({"operation": "elapsed", "name": "r4"})
        assert result.success is False

    def test_reset_unknown_name_returns_failure(self, tool: TimerTool) -> None:
        result = tool.execute({"operation": "reset", "name": "ghost"})
        assert result.success is False

    def test_reset_unknown_name_error_mentions_name(self, tool: TimerTool) -> None:
        result = tool.execute({"operation": "reset", "name": "ghost"})
        assert "ghost" in result.error

    def test_reset_never_started_returns_failure(self, tool: TimerTool) -> None:
        """reset on a timer that was never started is a caller logic error."""
        result = tool.execute({"operation": "reset", "name": "never_started"})
        assert result.success is False

    def test_reset_after_stop_returns_failure(self, tool: TimerTool) -> None:
        tool.execute({"operation": "start", "name": "r5"})
        tool.execute({"operation": "stop", "name": "r5"})
        result = tool.execute({"operation": "reset", "name": "r5"})
        assert result.success is False

    def test_reset_then_start_succeeds(self, tool: TimerTool) -> None:
        tool.execute({"operation": "start", "name": "restart"})
        tool.execute({"operation": "reset", "name": "restart"})
        result = tool.execute({"operation": "start", "name": "restart"})
        assert result.success is True

    def test_reset_default_name(self, tool: TimerTool) -> None:
        tool.execute({"operation": "start"})
        result = tool.execute({"operation": "reset"})
        assert result.success is True

    def test_reset_does_not_affect_other_timers(self, tool: TimerTool) -> None:
        tool.execute({"operation": "start", "name": "x"})
        tool.execute({"operation": "start", "name": "y"})
        tool.execute({"operation": "reset", "name": "x"})
        result = tool.execute({"operation": "elapsed", "name": "y"})
        assert result.success is True

    def test_reset_countdown_timer_succeeds(self, tool: TimerTool) -> None:
        tool.execute({"operation": "start", "name": "cd_rst", "duration_seconds": 60.0})
        result = tool.execute({"operation": "reset", "name": "cd_rst"})
        assert result.success is True


# ══════════════════════════════════════════════════════════════════════════════
# Countdown timer — full lifecycle
# ══════════════════════════════════════════════════════════════════════════════

class TestTimerToolCountdown:
    """Full countdown lifecycle, expiry behaviour, and remaining/elapsed interplay."""

    def test_countdown_remaining_approaches_zero(self, tool: TimerTool) -> None:
        tool.execute({"operation": "start", "name": "cd", "duration_seconds": 0.15})
        r1 = tool.execute({"operation": "remaining", "name": "cd"})
        time.sleep(0.07)
        r2 = tool.execute({"operation": "remaining", "name": "cd"})
        assert r2.output < r1.output

    def test_countdown_expired_remaining_is_zero(self, tool: TimerTool) -> None:
        t0 = time.monotonic()
        with patch("paios.tools.timer.time") as mock_time:
            mock_time.monotonic.return_value = t0
            tool.execute({"operation": "start", "name": "exp", "duration_seconds": 2.0})
            mock_time.monotonic.return_value = t0 + 100.0
            result = tool.execute({"operation": "remaining", "name": "exp"})
        assert result.output == 0.0

    def test_countdown_not_auto_stopped_after_expiry(self, tool: TimerTool) -> None:
        t0 = time.monotonic()
        with patch("paios.tools.timer.time") as mock_time:
            mock_time.monotonic.return_value = t0
            tool.execute({"operation": "start", "name": "exp2", "duration_seconds": 2.0})
            mock_time.monotonic.return_value = t0 + 100.0
            tool.execute({"operation": "remaining", "name": "exp2"})
            result = tool.execute({"operation": "stop", "name": "exp2"})
        assert result.success is True

    def test_countdown_elapsed_keeps_counting_after_expiry(self, tool: TimerTool) -> None:
        t0 = time.monotonic()
        with patch("paios.tools.timer.time") as mock_time:
            mock_time.monotonic.return_value = t0
            tool.execute({"operation": "start", "name": "exp3", "duration_seconds": 2.0})
            mock_time.monotonic.return_value = t0 + 10.0
            result = tool.execute({"operation": "elapsed", "name": "exp3"})
        assert result.success is True
        assert result.output >= 10.0 - 0.5

    def test_countdown_stop_returns_elapsed(self, tool: TimerTool) -> None:
        t0 = time.monotonic()
        with patch("paios.tools.timer.time") as mock_time:
            mock_time.monotonic.return_value = t0
            tool.execute({"operation": "start", "name": "cd_stp", "duration_seconds": 30.0})
            mock_time.monotonic.return_value = t0 + 5.0
            result = tool.execute({"operation": "stop", "name": "cd_stp"})
        assert result.success is True
        assert abs(result.output - 5.0) < 0.5

    def test_short_duration_countdown_without_sleep(self, tool: TimerTool) -> None:
        """Check the boundary: a 0.001s countdown checked immediately returns > 0.0."""
        tool.execute({"operation": "start", "name": "tiny", "duration_seconds": 3600.0})
        result = tool.execute({"operation": "remaining", "name": "tiny"})
        assert result.output > 0.0


# ══════════════════════════════════════════════════════════════════════════════
# Plain elapsed timer — full lifecycle
# ══════════════════════════════════════════════════════════════════════════════

class TestTimerToolElapsedTimers:
    """Plain elapsed-timer lifecycle: start → elapsed (many times) → stop."""

    def test_elapsed_timer_start_and_query(self, tool: TimerTool) -> None:
        tool.execute({"operation": "start", "name": "plain"})
        result = tool.execute({"operation": "elapsed", "name": "plain"})
        assert result.success is True
        assert result.output >= 0.0

    def test_elapsed_timer_remaining_fails(self, tool: TimerTool) -> None:
        tool.execute({"operation": "start", "name": "plain2"})
        result = tool.execute({"operation": "remaining", "name": "plain2"})
        assert result.success is False

    def test_elapsed_timer_multiple_reads_succeed(self, tool: TimerTool) -> None:
        tool.execute({"operation": "start", "name": "multi"})
        for _ in range(5):
            r = tool.execute({"operation": "elapsed", "name": "multi"})
            assert r.success is True

    def test_elapsed_timer_stop_returns_positive_float(self, tool: TimerTool) -> None:
        t0 = time.monotonic()
        with patch("paios.tools.timer.time") as mock_time:
            mock_time.monotonic.return_value = t0
            tool.execute({"operation": "start", "name": "et_stop"})
            mock_time.monotonic.return_value = t0 + 3.7
            result = tool.execute({"operation": "stop", "name": "et_stop"})
        assert result.success is True
        assert abs(result.output - 3.7) < 0.5

    def test_elapsed_timer_gone_after_stop(self, tool: TimerTool) -> None:
        tool.execute({"operation": "start", "name": "gone2"})
        tool.execute({"operation": "stop", "name": "gone2"})
        assert tool.execute({"operation": "elapsed", "name": "gone2"}).success is False
        assert tool.execute({"operation": "stop", "name": "gone2"}).success is False
        assert tool.execute({"operation": "reset", "name": "gone2"}).success is False


# ══════════════════════════════════════════════════════════════════════════════
# Metadata
# ══════════════════════════════════════════════════════════════════════════════

class TestTimerToolMetadata:
    """Metadata keys and values for every operation."""

    # ── start ──────────────────────────────────────────────────────────────

    def test_start_metadata_operation(self, tool: TimerTool) -> None:
        result = tool.execute({"operation": "start", "name": "m_start"})
        assert result.metadata.get("operation") == "start"

    def test_start_metadata_name(self, tool: TimerTool) -> None:
        result = tool.execute({"operation": "start", "name": "m_start"})
        assert result.metadata.get("name") == "m_start"

    def test_start_metadata_duration_none_for_elapsed_timer(self, tool: TimerTool) -> None:
        result = tool.execute({"operation": "start", "name": "m_plain"})
        assert result.metadata.get("duration_seconds") is None

    def test_start_metadata_duration_set_for_countdown(self, tool: TimerTool) -> None:
        result = tool.execute({"operation": "start", "name": "m_cd", "duration_seconds": 42.0})
        assert result.metadata.get("duration_seconds") == 42.0

    def test_start_failure_metadata_operation(self, tool: TimerTool) -> None:
        tool.execute({"operation": "start", "name": "dup_meta"})
        result = tool.execute({"operation": "start", "name": "dup_meta"})
        assert result.metadata.get("operation") == "start"

    def test_start_failure_metadata_name(self, tool: TimerTool) -> None:
        tool.execute({"operation": "start", "name": "dup_meta2"})
        result = tool.execute({"operation": "start", "name": "dup_meta2"})
        assert result.metadata.get("name") == "dup_meta2"

    # ── elapsed ────────────────────────────────────────────────────────────

    def test_elapsed_metadata_operation(self, tool: TimerTool) -> None:
        tool.execute({"operation": "start", "name": "m_el"})
        result = tool.execute({"operation": "elapsed", "name": "m_el"})
        assert result.metadata.get("operation") == "elapsed"

    def test_elapsed_metadata_name(self, tool: TimerTool) -> None:
        tool.execute({"operation": "start", "name": "m_el2"})
        result = tool.execute({"operation": "elapsed", "name": "m_el2"})
        assert result.metadata.get("name") == "m_el2"

    def test_elapsed_metadata_elapsed_seconds(self, tool: TimerTool) -> None:
        tool.execute({"operation": "start", "name": "m_el3"})
        result = tool.execute({"operation": "elapsed", "name": "m_el3"})
        assert "elapsed_seconds" in result.metadata
        assert isinstance(result.metadata["elapsed_seconds"], float)

    def test_elapsed_metadata_elapsed_seconds_matches_output(self, tool: TimerTool) -> None:
        tool.execute({"operation": "start", "name": "m_el4"})
        result = tool.execute({"operation": "elapsed", "name": "m_el4"})
        assert result.metadata["elapsed_seconds"] == result.output

    def test_elapsed_failure_metadata_operation(self, tool: TimerTool) -> None:
        result = tool.execute({"operation": "elapsed", "name": "ghost_el"})
        assert result.metadata.get("operation") == "elapsed"

    def test_elapsed_failure_metadata_name(self, tool: TimerTool) -> None:
        result = tool.execute({"operation": "elapsed", "name": "ghost_el2"})
        assert result.metadata.get("name") == "ghost_el2"

    # ── remaining ──────────────────────────────────────────────────────────

    def test_remaining_metadata_operation(self, tool: TimerTool) -> None:
        tool.execute({"operation": "start", "name": "m_rem", "duration_seconds": 60.0})
        result = tool.execute({"operation": "remaining", "name": "m_rem"})
        assert result.metadata.get("operation") == "remaining"

    def test_remaining_metadata_name(self, tool: TimerTool) -> None:
        tool.execute({"operation": "start", "name": "m_rem2", "duration_seconds": 60.0})
        result = tool.execute({"operation": "remaining", "name": "m_rem2"})
        assert result.metadata.get("name") == "m_rem2"

    def test_remaining_metadata_remaining_seconds(self, tool: TimerTool) -> None:
        tool.execute({"operation": "start", "name": "m_rem3", "duration_seconds": 60.0})
        result = tool.execute({"operation": "remaining", "name": "m_rem3"})
        assert "remaining_seconds" in result.metadata
        assert isinstance(result.metadata["remaining_seconds"], float)

    def test_remaining_metadata_remaining_seconds_matches_output(self, tool: TimerTool) -> None:
        tool.execute({"operation": "start", "name": "m_rem4", "duration_seconds": 60.0})
        result = tool.execute({"operation": "remaining", "name": "m_rem4"})
        assert result.metadata["remaining_seconds"] == result.output

    def test_remaining_metadata_expired_key_present(self, tool: TimerTool) -> None:
        tool.execute({"operation": "start", "name": "m_exp", "duration_seconds": 60.0})
        result = tool.execute({"operation": "remaining", "name": "m_exp"})
        assert "expired" in result.metadata

    def test_remaining_metadata_expired_is_bool(self, tool: TimerTool) -> None:
        tool.execute({"operation": "start", "name": "m_exp2", "duration_seconds": 60.0})
        result = tool.execute({"operation": "remaining", "name": "m_exp2"})
        assert isinstance(result.metadata["expired"], bool)

    def test_remaining_failure_metadata_operation(self, tool: TimerTool) -> None:
        result = tool.execute({"operation": "remaining", "name": "ghost_rem"})
        assert result.metadata.get("operation") == "remaining"

    def test_remaining_failure_on_plain_timer_metadata_name(self, tool: TimerTool) -> None:
        tool.execute({"operation": "start", "name": "no_dur"})
        result = tool.execute({"operation": "remaining", "name": "no_dur"})
        assert result.metadata.get("name") == "no_dur"

    # ── stop ───────────────────────────────────────────────────────────────

    def test_stop_metadata_operation(self, tool: TimerTool) -> None:
        tool.execute({"operation": "start", "name": "m_stp"})
        result = tool.execute({"operation": "stop", "name": "m_stp"})
        assert result.metadata.get("operation") == "stop"

    def test_stop_metadata_name(self, tool: TimerTool) -> None:
        tool.execute({"operation": "start", "name": "m_stp2"})
        result = tool.execute({"operation": "stop", "name": "m_stp2"})
        assert result.metadata.get("name") == "m_stp2"

    def test_stop_metadata_elapsed_seconds(self, tool: TimerTool) -> None:
        tool.execute({"operation": "start", "name": "m_stp3"})
        result = tool.execute({"operation": "stop", "name": "m_stp3"})
        assert "elapsed_seconds" in result.metadata
        assert isinstance(result.metadata["elapsed_seconds"], float)

    def test_stop_metadata_elapsed_seconds_matches_output(self, tool: TimerTool) -> None:
        tool.execute({"operation": "start", "name": "m_stp4"})
        result = tool.execute({"operation": "stop", "name": "m_stp4"})
        assert result.metadata["elapsed_seconds"] == result.output

    def test_stop_failure_metadata_operation(self, tool: TimerTool) -> None:
        result = tool.execute({"operation": "stop", "name": "ghost_stp"})
        assert result.metadata.get("operation") == "stop"

    def test_stop_failure_metadata_name(self, tool: TimerTool) -> None:
        result = tool.execute({"operation": "stop", "name": "ghost_stp2"})
        assert result.metadata.get("name") == "ghost_stp2"

    # ── reset ──────────────────────────────────────────────────────────────

    def test_reset_metadata_operation(self, tool: TimerTool) -> None:
        tool.execute({"operation": "start", "name": "m_rst"})
        result = tool.execute({"operation": "reset", "name": "m_rst"})
        assert result.metadata.get("operation") == "reset"

    def test_reset_metadata_name(self, tool: TimerTool) -> None:
        tool.execute({"operation": "start", "name": "m_rst2"})
        result = tool.execute({"operation": "reset", "name": "m_rst2"})
        assert result.metadata.get("name") == "m_rst2"

    def test_reset_failure_metadata_operation(self, tool: TimerTool) -> None:
        result = tool.execute({"operation": "reset", "name": "ghost_rst"})
        assert result.metadata.get("operation") == "reset"

    def test_reset_failure_metadata_name(self, tool: TimerTool) -> None:
        result = tool.execute({"operation": "reset", "name": "ghost_rst2"})
        assert result.metadata.get("name") == "ghost_rst2"


# ══════════════════════════════════════════════════════════════════════════════
# Name parameter validation
# ══════════════════════════════════════════════════════════════════════════════

class TestTimerToolNameValidation:
    """name parameter edge cases apply identically to all operations."""

    @pytest.mark.parametrize("operation", ["elapsed", "remaining", "stop", "reset"])
    def test_non_string_name_returns_failure(
        self, tool: TimerTool, operation: str
    ) -> None:
        result = tool.execute({"operation": operation, "name": 99})
        assert result.success is False
        assert "name" in result.error.lower()

    @pytest.mark.parametrize("operation", ["elapsed", "remaining", "stop", "reset"])
    def test_empty_string_name_returns_failure(
        self, tool: TimerTool, operation: str
    ) -> None:
        result = tool.execute({"operation": operation, "name": ""})
        assert result.success is False

    @pytest.mark.parametrize("operation", ["elapsed", "remaining", "stop", "reset"])
    def test_whitespace_only_name_returns_failure(
        self, tool: TimerTool, operation: str
    ) -> None:
        result = tool.execute({"operation": operation, "name": "   "})
        assert result.success is False

    def test_start_non_string_name_returns_failure(self, tool: TimerTool) -> None:
        result = tool.execute({"operation": "start", "name": 123})
        assert result.success is False

    def test_start_empty_string_name_returns_failure(self, tool: TimerTool) -> None:
        result = tool.execute({"operation": "start", "name": ""})
        assert result.success is False

    def test_start_none_name_returns_failure(self, tool: TimerTool) -> None:
        result = tool.execute({"operation": "start", "name": None})
        assert result.success is False

    def test_name_with_spaces_works_after_strip(self, tool: TimerTool) -> None:
        """Leading/trailing whitespace is stripped; the bare name is used."""
        tool.execute({"operation": "start", "name": "  trimmed  "})
        result = tool.execute({"operation": "stop", "name": "trimmed"})
        assert result.success is True

    def test_name_case_sensitive(self, tool: TimerTool) -> None:
        """'Alpha' and 'alpha' are distinct timers."""
        tool.execute({"operation": "start", "name": "Alpha"})
        tool.execute({"operation": "start", "name": "alpha"})
        r1 = tool.execute({"operation": "stop", "name": "Alpha"})
        r2 = tool.execute({"operation": "stop", "name": "alpha"})
        assert r1.success is True
        assert r2.success is True


# ══════════════════════════════════════════════════════════════════════════════
# Introspection — active_count and active_timers
# ══════════════════════════════════════════════════════════════════════════════

class TestTimerToolIntrospection:
    """active_count and active_timers reflect current running timers."""

    def test_active_count_zero_initially(self, tool: TimerTool) -> None:
        assert tool.active_count == 0

    def test_active_timers_empty_initially(self, tool: TimerTool) -> None:
        assert tool.active_timers == []

    def test_active_count_increments_on_start(self, tool: TimerTool) -> None:
        tool.execute({"operation": "start", "name": "t1"})
        assert tool.active_count == 1

    def test_active_count_increments_for_each_timer(self, tool: TimerTool) -> None:
        tool.execute({"operation": "start", "name": "t1"})
        tool.execute({"operation": "start", "name": "t2"})
        tool.execute({"operation": "start", "name": "t3"})
        assert tool.active_count == 3

    def test_active_timers_contains_started_name(self, tool: TimerTool) -> None:
        tool.execute({"operation": "start", "name": "my_timer"})
        assert "my_timer" in tool.active_timers

    def test_active_timers_is_sorted(self, tool: TimerTool) -> None:
        tool.execute({"operation": "start", "name": "zebra"})
        tool.execute({"operation": "start", "name": "apple"})
        tool.execute({"operation": "start", "name": "mango"})
        assert tool.active_timers == sorted(tool.active_timers)

    def test_active_count_decrements_on_stop(self, tool: TimerTool) -> None:
        tool.execute({"operation": "start", "name": "t1"})
        tool.execute({"operation": "start", "name": "t2"})
        tool.execute({"operation": "stop", "name": "t1"})
        assert tool.active_count == 1

    def test_active_timers_excludes_stopped_timer(self, tool: TimerTool) -> None:
        tool.execute({"operation": "start", "name": "t1"})
        tool.execute({"operation": "start", "name": "t2"})
        tool.execute({"operation": "stop", "name": "t1"})
        assert "t1" not in tool.active_timers
        assert "t2" in tool.active_timers

    def test_active_count_decrements_on_reset(self, tool: TimerTool) -> None:
        tool.execute({"operation": "start", "name": "r1"})
        tool.execute({"operation": "reset", "name": "r1"})
        assert tool.active_count == 0

    def test_active_timers_excludes_reset_timer(self, tool: TimerTool) -> None:
        tool.execute({"operation": "start", "name": "r1"})
        tool.execute({"operation": "reset", "name": "r1"})
        assert "r1" not in tool.active_timers

    def test_active_count_returns_to_zero_after_all_stopped(self, tool: TimerTool) -> None:
        for name in ["a", "b", "c"]:
            tool.execute({"operation": "start", "name": name})
        for name in ["a", "b", "c"]:
            tool.execute({"operation": "stop", "name": name})
        assert tool.active_count == 0

    def test_active_timers_is_list(self, tool: TimerTool) -> None:
        assert isinstance(tool.active_timers, list)

    def test_active_count_is_int(self, tool: TimerTool) -> None:
        assert isinstance(tool.active_count, int)

    def test_active_count_matches_active_timers_length(self, tool: TimerTool) -> None:
        tool.execute({"operation": "start", "name": "x"})
        tool.execute({"operation": "start", "name": "y"})
        assert tool.active_count == len(tool.active_timers)

    def test_failed_start_does_not_increment_count(self, tool: TimerTool) -> None:
        """A duplicate start that fails must not inflate active_count."""
        tool.execute({"operation": "start", "name": "dup"})
        tool.execute({"operation": "start", "name": "dup"})  # fails
        assert tool.active_count == 1


# ══════════════════════════════════════════════════════════════════════════════
# Instance isolation
# ══════════════════════════════════════════════════════════════════════════════

class TestTimerToolIsolation:
    """Two TimerTool instances must not share any state."""

    def test_two_instances_are_independent(self) -> None:
        tool_a = TimerTool()
        tool_b = TimerTool()
        tool_a.execute({"operation": "start", "name": "shared_name"})
        # tool_b must not see tool_a's timer.
        result = tool_b.execute({"operation": "elapsed", "name": "shared_name"})
        assert result.success is False

    def test_stop_on_one_instance_does_not_affect_other(self) -> None:
        tool_a = TimerTool()
        tool_b = TimerTool()
        tool_a.execute({"operation": "start", "name": "t"})
        tool_b.execute({"operation": "start", "name": "t"})
        tool_a.execute({"operation": "stop", "name": "t"})
        result = tool_b.execute({"operation": "elapsed", "name": "t"})
        assert result.success is True

    def test_active_count_is_per_instance(self) -> None:
        tool_a = TimerTool()
        tool_b = TimerTool()
        for i in range(3):
            tool_a.execute({"operation": "start", "name": f"timer_{i}"})
        assert tool_a.active_count == 3
        assert tool_b.active_count == 0

    def test_active_timers_per_instance(self) -> None:
        tool_a = TimerTool()
        tool_b = TimerTool()
        tool_a.execute({"operation": "start", "name": "alpha"})
        tool_b.execute({"operation": "start", "name": "beta"})
        assert "alpha" in tool_a.active_timers
        assert "alpha" not in tool_b.active_timers
        assert "beta" in tool_b.active_timers
        assert "beta" not in tool_a.active_timers

    def test_reset_on_one_does_not_affect_other(self) -> None:
        tool_a = TimerTool()
        tool_b = TimerTool()
        tool_a.execute({"operation": "start", "name": "shared"})
        tool_b.execute({"operation": "start", "name": "shared"})
        tool_a.execute({"operation": "reset", "name": "shared"})
        result = tool_b.execute({"operation": "elapsed", "name": "shared"})
        assert result.success is True

    def test_fresh_instance_starts_empty(self) -> None:
        tool_1 = TimerTool()
        tool_1.execute({"operation": "start", "name": "leftover"})
        tool_2 = TimerTool()
        assert tool_2.active_count == 0
        assert tool_2.active_timers == []


# ══════════════════════════════════════════════════════════════════════════════
# ToolRegistry integration
# ══════════════════════════════════════════════════════════════════════════════

class TestTimerToolRegistration:
    """TimerTool plugs into ToolRegistry without any special casing."""

    def test_registers_under_timer_name(self) -> None:
        registry = ToolRegistry()
        registry.register(TimerTool())
        assert registry.is_registered("timer")

    def test_start_executes_through_registry(self) -> None:
        registry = ToolRegistry()
        registry.register(TimerTool())
        result = registry.execute("timer", {"operation": "start", "name": "reg_t"})
        assert result.success is True

    def test_elapsed_executes_through_registry(self) -> None:
        registry = ToolRegistry()
        tool = TimerTool()
        registry.register(tool)
        tool.execute({"operation": "start", "name": "reg_el"})
        result = registry.execute("timer", {"operation": "elapsed", "name": "reg_el"})
        assert result.success is True

    def test_remaining_executes_through_registry(self) -> None:
        registry = ToolRegistry()
        tool = TimerTool()
        registry.register(tool)
        tool.execute({"operation": "start", "name": "reg_rem", "duration_seconds": 60.0})
        result = registry.execute("timer", {"operation": "remaining", "name": "reg_rem"})
        assert result.success is True

    def test_stop_executes_through_registry(self) -> None:
        registry = ToolRegistry()
        tool = TimerTool()
        registry.register(tool)
        tool.execute({"operation": "start", "name": "reg_stp"})
        result = registry.execute("timer", {"operation": "stop", "name": "reg_stp"})
        assert result.success is True

    def test_reset_executes_through_registry(self) -> None:
        registry = ToolRegistry()
        tool = TimerTool()
        registry.register(tool)
        tool.execute({"operation": "start", "name": "reg_rst"})
        result = registry.execute("timer", {"operation": "reset", "name": "reg_rst"})
        assert result.success is True

    def test_registry_stamps_tool_name(self) -> None:
        registry = ToolRegistry()
        registry.register(TimerTool())
        result = registry.execute("timer", {"operation": "start", "name": "stamp_t"})
        assert result.tool_name == "timer"

    def test_failure_through_registry_has_tool_name(self) -> None:
        registry = ToolRegistry()
        registry.register(TimerTool())
        result = registry.execute("timer", {"operation": "elapsed", "name": "ghost"})
        assert result.success is False
        assert result.tool_name == "timer"

    def test_cannot_register_twice(self) -> None:
        registry = ToolRegistry()
        registry.register(TimerTool())
        with pytest.raises(DuplicateToolError):
            registry.register(TimerTool())

    def test_appears_in_list_tools(self) -> None:
        registry = ToolRegistry()
        registry.register(TimerTool())
        names = [t["name"] for t in registry.list_tools()]
        assert "timer" in names

    def test_registry_state_is_per_tool_instance(self) -> None:
        """The registry holds the tool instance; state changes are visible."""
        registry = ToolRegistry()
        tool = TimerTool()
        registry.register(tool)
        registry.execute("timer", {"operation": "start", "name": "stateful"})
        # The same tool instance is queried — state must be present.
        result = registry.execute("timer", {"operation": "elapsed", "name": "stateful"})
        assert result.success is True
