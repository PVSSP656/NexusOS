"""
tools/timer.py — TimerTool: named countdown and elapsed timers.

Single responsibility:
    Maintain a set of named timers that agents and the orchestrator can
    start, query, and stop without needing to track timestamps themselves.
    Each timer records its start time and an optional total duration so
    the caller can later ask how much time has elapsed or how many seconds
    remain on a countdown.

Operation dispatch:
    TimerTool is a multi-operation tool. The caller selects an operation
    via the ``operation`` parameter and supplies the keys required by that
    operation. Unknown parameters are silently ignored per the ToolPort
    contract.

Supported operations:

    start
        Start a named timer. If no name is given the default name
        ``"default"`` is used. An optional ``duration_seconds`` turns the
        timer into a countdown; ``remaining`` can then be queried on it.
        Starting a timer that is already running returns a failure — use
        ``reset`` first if you want to restart from zero.
        Parameters:
            name             (str,   optional) — Timer name. Default: ``"default"``.
            duration_seconds (float, optional) — Total countdown duration in
                                                  seconds. Must be positive.
                                                  Omit for a plain elapsed timer.
        Output: str — confirmation message including the timer name.
        Metadata keys: operation, name, duration_seconds (or None).

    elapsed
        Return the number of seconds that have elapsed since the timer was
        started. The timer keeps running — calling ``elapsed`` does not stop it.
        Parameters:
            name (str, optional) — Timer name. Default: ``"default"``.
        Output: float — elapsed seconds (always >= 0.0).
        Metadata keys: operation, name, elapsed_seconds.

    remaining
        Return the number of seconds left on a countdown timer. Returns a
        failure if the named timer has no ``duration_seconds`` set, because
        ``remaining`` is undefined for plain elapsed timers.
        If the countdown has already expired the output is ``0.0`` (never
        negative). The timer is NOT stopped automatically on expiry — call
        ``stop`` when you are done with it.
        Parameters:
            name (str, optional) — Timer name. Default: ``"default"``.
        Output: float — seconds remaining (>= 0.0).
        Metadata keys: operation, name, remaining_seconds, expired (bool).

    stop
        Stop a named timer and return the total elapsed seconds at the
        moment it was stopped. After stopping, the timer is removed from
        the registry — ``elapsed``, ``remaining``, and ``stop`` will all
        return failures until the timer is started again.
        Parameters:
            name (str, optional) — Timer name. Default: ``"default"``.
        Output: float — total elapsed seconds at the moment of stopping.
        Metadata keys: operation, name, elapsed_seconds.

    reset
        Stop and remove a named timer without returning elapsed time. Useful
        when the caller wants to restart a timer from zero (reset then start)
        or discard a timer that is no longer needed. Unlike ``stop``, reset
        on a timer that does not exist is also a failure — it means the
        caller has a logic error (resetting something that was never started).
        Parameters:
            name (str, optional) — Timer name. Default: ``"default"``.
        Output: str — confirmation message.
        Metadata keys: operation, name.

State model:
    Each running timer is stored as a _TimerRecord::

        _timers[name] = _TimerRecord(
            start_mono=float,            # time.monotonic() at start
            duration_seconds=float|None, # countdown total, or None
        )

    ``time.monotonic()`` is used for all timing so clock adjustments
    (NTP, daylight-saving, manual clock changes) cannot cause negative or
    wildly incorrect elapsed values.

    State is per-instance. There is no module-level singleton. The
    ToolRegistry holds one instance and injects it into agents at
    construction time — this is identical to how FileTool operates.

Safety:
    All errors (unknown timer names, wrong types, missing required keys,
    negative durations) return ToolResult(success=False, error=...) and
    never raise. The caller always checks ``result.success``.

Parameters summary:
    operation        "start" | "elapsed" | "remaining" | "stop" | "reset"
    name             str     — timer name (all operations, optional, default "default")
    duration_seconds float   — countdown total seconds (start only, optional)

Registry key:  "timer"
Output types:  str (start, reset), float (elapsed, remaining, stop)
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Any

from paios.core.ports.tool import ToolResult
from paios.observability.logger import get_logger
from paios.tools.base import BaseTool

log = get_logger(__name__)

# ── Constants ─────────────────────────────────────────────────────────────────

_DEFAULT_TIMER_NAME: str = "default"

_SUPPORTED_OPERATIONS: frozenset[str] = frozenset({
    "start",
    "elapsed",
    "remaining",
    "stop",
    "reset",
})

_MAX_DURATION_SECONDS: float = 86_400.0  # 24 hours — sanity cap


# ── Internal timer record ─────────────────────────────────────────────────────

@dataclass
class _TimerRecord:
    """
    Internal record for a single running timer.

    Not part of the public API. Only TimerTool creates and reads these.
    ``start_mono`` is always ``time.monotonic()`` at the moment ``start``
    was called. ``duration_seconds`` is None for plain elapsed timers and
    a positive float for countdown timers.
    """

    start_mono: float
    duration_seconds: float | None = field(default=None)


# ── Tool implementation ───────────────────────────────────────────────────────

class TimerTool(BaseTool):
    """
    Stateful named-timer tool dispatched by an ``operation`` parameter.

    Supports starting timers, querying elapsed or remaining time,
    stopping timers, and resetting (discarding) them. All timers are
    identified by a string name; the default name is ``"default"`` when
    no ``name`` parameter is supplied.

    Uses ``time.monotonic()`` internally so wall-clock adjustments cannot
    produce incorrect elapsed values.

    State is instance-level — each TimerTool instance has its own isolated
    timer dict. No module-level globals or singletons.

    Registry key:  ``"timer"``
    Dispatch key:  ``"operation"``

    Example::

        tool = TimerTool()

        # Start a plain elapsed timer
        result = tool.execute({"operation": "start", "name": "study"})
        assert result.success is True       # "Timer 'study' started."

        # ... time passes ...

        result = tool.execute({"operation": "elapsed", "name": "study"})
        assert result.success is True
        assert isinstance(result.output, float)   # e.g. 3.14

        # Start a 60-second countdown
        tool.execute({"operation": "start", "name": "dpp", "duration_seconds": 60.0})
        result = tool.execute({"operation": "remaining", "name": "dpp"})
        assert result.output <= 60.0

        # Stop and discard
        result = tool.execute({"operation": "stop", "name": "study"})
        assert isinstance(result.output, float)   # total elapsed
    """

    def __init__(self) -> None:
        # Private, instance-level timer storage.
        # Key: timer name (str). Value: _TimerRecord.
        self._timers: dict[str, _TimerRecord] = {}

    @property
    def name(self) -> str:
        return "timer"

    @property
    def description(self) -> str:
        return (
            "Named timer tool: start, query elapsed time, query remaining time "
            "on a countdown, stop, or reset individual timers identified by "
            "name. Select the operation via the 'operation' parameter "
            "('start', 'elapsed', 'remaining', 'stop', 'reset')."
        )

    def _run(self, parameters: dict[str, Any]) -> ToolResult:
        """
        Dispatch to the requested timer operation.

        Args:
            parameters: Must contain an ``operation`` key whose value is one
                        of ``"start"``, ``"elapsed"``, ``"remaining"``,
                        ``"stop"``, or ``"reset"``. All operations accept an
                        optional ``name`` key (default ``"default"``). The
                        ``start`` operation also accepts ``duration_seconds``
                        for countdown mode. Unknown keys are silently ignored.

        Returns:
            ToolResult — always. ``success=False`` for unknown or missing
            operations, bad parameter types, and timer-state errors (e.g.
            starting a timer that already runs, querying a timer that does
            not exist).
        """
        operation = parameters.get("operation", "")

        # ── Validate operation ─────────────────────────────────────────────

        if not isinstance(operation, str) or not operation.strip():
            return ToolResult(
                success=False,
                error=(
                    "Missing required parameter 'operation'. "
                    f"Supported operations: {sorted(_SUPPORTED_OPERATIONS)}."
                ),
            )

        operation = operation.strip()

        if operation not in _SUPPORTED_OPERATIONS:
            return ToolResult(
                success=False,
                error=(
                    f"Unknown operation {operation!r}. "
                    f"Supported operations: {sorted(_SUPPORTED_OPERATIONS)}."
                ),
                metadata={"operation": operation},
            )

        # ── Dispatch ───────────────────────────────────────────────────────

        if operation == "start":
            return self._start(parameters)
        if operation == "elapsed":
            return self._elapsed(parameters)
        if operation == "remaining":
            return self._remaining(parameters)
        if operation == "stop":
            return self._stop(parameters)
        # operation == "reset" — the only remaining branch
        return self._reset(parameters)

    # ── Private helpers ───────────────────────────────────────────────────

    def _resolve_name(self, parameters: dict[str, Any]) -> tuple[str, ToolResult | None]:
        """
        Extract and validate the ``name`` parameter.

        Returns:
            (name, None)        — valid name extracted.
            ("", ToolResult)    — validation failed; return the ToolResult.
        """
        name = parameters.get("name", _DEFAULT_TIMER_NAME)

        if not isinstance(name, str):
            err: ToolResult = ToolResult(
                success=False,
                error=(
                    f"'name' must be a string, "
                    f"got {type(name).__name__!r}."
                ),
            )
            return "", err

        name = name.strip()

        if not name:
            err = ToolResult(
                success=False,
                error="'name' must be a non-empty string.",
            )
            return "", err

        return name, None

    # ── Operation handlers ────────────────────────────────────────────────

    def _start(self, parameters: dict[str, Any]) -> ToolResult:
        """
        Start a named timer, optionally with a countdown duration.

        Fails if a timer with the same name is already running — the
        caller must ``stop`` or ``reset`` it first.

        Args:
            parameters: Expects ``name`` (str, optional),
                        ``duration_seconds`` (float, optional).

        Returns:
            ToolResult(success=True, output=str) on success.
            ToolResult(success=False, error=...) on validation or state error.
        """
        name, err = self._resolve_name(parameters)
        if err is not None:
            return err

        # ── Validate duration_seconds if supplied ──────────────────────────

        raw_duration = parameters.get("duration_seconds", None)
        duration: float | None = None

        if raw_duration is not None:
            if isinstance(raw_duration, bool) or not isinstance(raw_duration, (int, float)):
                return ToolResult(
                    success=False,
                    error=(
                        f"'duration_seconds' must be a positive number, "
                        f"got {type(raw_duration).__name__!r}."
                    ),
                    metadata={"operation": "start", "name": name},
                )

            duration = float(raw_duration)

            if duration <= 0.0:
                return ToolResult(
                    success=False,
                    error=(
                        f"'duration_seconds' must be a positive number, "
                        f"got {duration!r}."
                    ),
                    metadata={"operation": "start", "name": name},
                )

            if duration > _MAX_DURATION_SECONDS:
                return ToolResult(
                    success=False,
                    error=(
                        f"'duration_seconds' exceeds the maximum allowed value "
                        f"of {_MAX_DURATION_SECONDS:.0f} seconds (24 hours)."
                    ),
                    metadata={"operation": "start", "name": name},
                )

        # ── State check ────────────────────────────────────────────────────

        if name in self._timers:
            return ToolResult(
                success=False,
                error=(
                    f"Timer {name!r} is already running. "
                    "Use 'stop' or 'reset' before starting again."
                ),
                metadata={"operation": "start", "name": name},
            )

        # ── Start the timer ────────────────────────────────────────────────

        self._timers[name] = _TimerRecord(
            start_mono=time.monotonic(),
            duration_seconds=duration,
        )

        log.debug(
            "timer_started",
            timer=name,
            duration_seconds=duration,
        )

        msg = (
            f"Timer {name!r} started"
            + (f" ({duration:.1f}s countdown)." if duration is not None else ".")
        )

        return ToolResult(
            success=True,
            output=msg,
            metadata={
                "operation": "start",
                "name": name,
                "duration_seconds": duration,
            },
        )

    def _elapsed(self, parameters: dict[str, Any]) -> ToolResult:
        """
        Return elapsed seconds since the timer was started.

        The timer keeps running. Calling elapsed does not stop it.

        Args:
            parameters: Expects ``name`` (str, optional).

        Returns:
            ToolResult(success=True, output=float) — elapsed seconds.
            ToolResult(success=False, error=...) if timer not found.
        """
        name, err = self._resolve_name(parameters)
        if err is not None:
            return err

        record = self._timers.get(name)
        if record is None:
            return ToolResult(
                success=False,
                error=(
                    f"No timer named {name!r} is running. "
                    "Start it first with operation='start'."
                ),
                metadata={"operation": "elapsed", "name": name},
            )

        elapsed_seconds = time.monotonic() - record.start_mono

        log.debug(
            "timer_elapsed",
            timer=name,
            elapsed_seconds=elapsed_seconds,
        )

        return ToolResult(
            success=True,
            output=elapsed_seconds,
            metadata={
                "operation": "elapsed",
                "name": name,
                "elapsed_seconds": elapsed_seconds,
            },
        )

    def _remaining(self, parameters: dict[str, Any]) -> ToolResult:
        """
        Return seconds remaining on a countdown timer.

        Fails if the timer was started without ``duration_seconds`` because
        ``remaining`` is undefined for plain elapsed timers.
        Returns 0.0 (not negative) when the countdown has already expired.
        The timer is NOT stopped automatically on expiry.

        Args:
            parameters: Expects ``name`` (str, optional).

        Returns:
            ToolResult(success=True, output=float) — remaining seconds (>= 0.0).
            ToolResult(success=False, error=...) if timer not found or has no
            duration.
        """
        name, err = self._resolve_name(parameters)
        if err is not None:
            return err

        record = self._timers.get(name)
        if record is None:
            return ToolResult(
                success=False,
                error=(
                    f"No timer named {name!r} is running. "
                    "Start it first with operation='start'."
                ),
                metadata={"operation": "remaining", "name": name},
            )

        if record.duration_seconds is None:
            return ToolResult(
                success=False,
                error=(
                    f"Timer {name!r} has no countdown duration. "
                    "Start it with 'duration_seconds' to use 'remaining'."
                ),
                metadata={"operation": "remaining", "name": name},
            )

        elapsed = time.monotonic() - record.start_mono
        remaining = max(0.0, record.duration_seconds - elapsed)
        expired = remaining == 0.0

        log.debug(
            "timer_remaining",
            timer=name,
            remaining_seconds=remaining,
            expired=expired,
        )

        return ToolResult(
            success=True,
            output=remaining,
            metadata={
                "operation": "remaining",
                "name": name,
                "remaining_seconds": remaining,
                "expired": expired,
            },
        )

    def _stop(self, parameters: dict[str, Any]) -> ToolResult:
        """
        Stop a named timer and return its total elapsed seconds.

        After stopping, the timer is removed. Subsequent ``elapsed``,
        ``remaining``, or ``stop`` calls for the same name will fail until
        it is started again.

        Args:
            parameters: Expects ``name`` (str, optional).

        Returns:
            ToolResult(success=True, output=float) — elapsed seconds at stop.
            ToolResult(success=False, error=...) if timer not found.
        """
        name, err = self._resolve_name(parameters)
        if err is not None:
            return err

        record = self._timers.get(name)
        if record is None:
            return ToolResult(
                success=False,
                error=(
                    f"No timer named {name!r} is running. "
                    "Start it first with operation='start'."
                ),
                metadata={"operation": "stop", "name": name},
            )

        elapsed_seconds = time.monotonic() - record.start_mono
        del self._timers[name]

        log.debug(
            "timer_stopped",
            timer=name,
            elapsed_seconds=elapsed_seconds,
        )

        return ToolResult(
            success=True,
            output=elapsed_seconds,
            metadata={
                "operation": "stop",
                "name": name,
                "elapsed_seconds": elapsed_seconds,
            },
        )

    def _reset(self, parameters: dict[str, Any]) -> ToolResult:
        """
        Stop and discard a named timer without returning elapsed time.

        Unlike ``stop``, reset is a one-way discard — the elapsed time is
        not surfaced. Use it when you want to restart a timer (reset then
        start) or clear one you no longer need.

        Fails if the named timer does not exist, because resetting a timer
        that was never started indicates a caller logic error.

        Args:
            parameters: Expects ``name`` (str, optional).

        Returns:
            ToolResult(success=True, output=str) — confirmation message.
            ToolResult(success=False, error=...) if timer not found.
        """
        name, err = self._resolve_name(parameters)
        if err is not None:
            return err

        if name not in self._timers:
            return ToolResult(
                success=False,
                error=(
                    f"No timer named {name!r} is running. "
                    "Nothing to reset."
                ),
                metadata={"operation": "reset", "name": name},
            )

        del self._timers[name]

        log.debug("timer_reset", timer=name)

        return ToolResult(
            success=True,
            output=f"Timer {name!r} reset.",
            metadata={"operation": "reset", "name": name},
        )

    # ── Introspection ─────────────────────────────────────────────────────

    @property
    def active_timers(self) -> list[str]:
        """Sorted list of names of currently running timers (for debugging)."""
        return sorted(self._timers.keys())

    @property
    def active_count(self) -> int:
        """Number of currently running timers."""
        return len(self._timers)
