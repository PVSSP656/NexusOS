"""
tools/system.py — SystemTool: read-only system information queries.

Single responsibility:
    Expose safe, read-only information about the host operating system,
    Python runtime, and current process so that agents can reason about
    the environment they are running in without being granted any write
    or execution access.

Operation dispatch:
    SystemTool is a multi-operation tool.  The caller selects an operation
    via the ``operation`` parameter and supplies the keys required by that
    operation.  Unknown parameters are silently ignored per the ToolPort
    contract.

Supported operations:

    platform_info
        Return a summary of the host OS: system name, release, version,
        machine architecture, and processor identifier.
        Parameters:
            (none beyond ``operation``)
        Output: dict with keys ``system``, ``release``, ``version``,
                ``machine``, ``processor``.
        Metadata keys: operation.

    python_version
        Return the active Python runtime version and implementation name.
        Parameters:
            (none beyond ``operation``)
        Output: dict with keys ``version`` (str, e.g. "3.12.3"),
                ``implementation`` (str, e.g. "CPython"), ``version_info``
                (list[int] of [major, minor, micro]).
        Metadata keys: operation.

    hostname
        Return the network hostname of the machine.
        Parameters:
            (none beyond ``operation``)
        Output: str — the hostname as reported by the OS.
        Metadata keys: operation.

    cwd
        Return the current working directory of the PAIOS process.
        Parameters:
            (none beyond ``operation``)
        Output: str — absolute path of the working directory.
        Metadata keys: operation.

    disk_info
        Return disk usage statistics for a given path.  Defaults to the
        current working directory if no path is specified.
        Parameters:
            path (str, optional) — Path on the filesystem to query.
                                   Must be an existing directory or file.
                                   Default: current working directory.
        Output: dict with keys ``path`` (str), ``total_bytes`` (int),
                ``used_bytes`` (int), ``free_bytes`` (int),
                ``used_percent`` (float, 0.0–100.0).
        Metadata keys: operation, path.

    process_info
        Return resource information for the current PAIOS process.
        Parameters:
            (none beyond ``operation``)
        Output: dict with keys ``pid`` (int), ``executable`` (str),
                ``rss_bytes`` (int, resident set size — memory actually held
                in RAM, from the OS resource accounting layer),
                ``cpu_count`` (int, logical CPU cores available to the OS).
        Metadata keys: operation, pid.

    uptime
        Return how long the system has been running since its last boot.
        On Linux this is read from /proc/uptime.  On Windows this uses
        ctypes.windll.kernel32.GetTickCount64().  On other platforms an
        error is returned because no reliable stdlib source exists.
        Parameters:
            (none beyond ``operation``)
        Output: dict with keys ``uptime_seconds`` (float),
                ``uptime_human`` (str, e.g. "2d 4h 13m 7s").
        Metadata keys: operation, uptime_seconds.

    environment_variable
        Read a single named environment variable.  A deny-list of
        sensitive key substrings is enforced; any variable whose name
        (case-insensitive) contains a blocked substring is refused
        unconditionally to prevent agents from accidentally leaking
        credentials into log output.
        Parameters:
            name (str, required) — The environment variable name to read.
        Output: str — the variable's value, or an empty string if the
                variable is set but empty.
        Failure: ToolResult(success=False) if the name is on the deny-list
                 or the variable is not set.
        Metadata keys: operation, name, found (bool).

Safety design:
    - No subprocess execution, shell execution, or eval() of any kind.
    - No write operations: environment is never modified.
    - No process management: only the current process's PID is exposed.
    - Disk info is purely read (shutil.disk_usage calls statvfs internally).
    - The environment deny-list blocks names containing PASSWORD, SECRET,
      KEY, TOKEN, API, CREDENTIAL, AUTH, PRIVATE, ACCESS — a whitelist
      approach would be too restrictive for general agent use.
    - Every operation is read-only at the OS level; none require elevated
      privileges.

Standard-library-only:
    This module imports only from the Python standard library:
        os, platform, shutil, sys, time (all built-in)
    No third-party packages are required or imported.

Parameters summary:
    operation  "platform_info" | "python_version" | "hostname" | "cwd" |
               "disk_info" | "process_info" | "uptime" | "environment_variable"
    path       str  — filesystem path (disk_info, optional)
    name       str  — environment variable name (environment_variable, required)

Registry key:  "system_tool"
Output types:  dict (platform_info, python_version, disk_info, process_info, uptime),
               str  (hostname, cwd, environment_variable)
"""

from __future__ import annotations

import os
import platform
import shutil
import sys
import time
from typing import Any

from paios.core.ports.tool import ToolResult
from paios.observability.logger import get_logger
from paios.tools.base import BaseTool

log = get_logger(__name__)

# ── Constants ─────────────────────────────────────────────────────────────────

_SUPPORTED_OPERATIONS: frozenset[str] = frozenset({
    "platform_info",
    "python_version",
    "hostname",
    "cwd",
    "disk_info",
    "process_info",
    "uptime",
    "environment_variable",
})

# Substrings that, if found (case-insensitive) in an environment variable name,
# cause environment_variable to refuse the request unconditionally.
# This is a security guard, not an access-control system.
_ENV_DENY_SUBSTRINGS: tuple[str, ...] = (
    "password",
    "passwd",
    "secret",
    "key",
    "token",
    "api",
    "credential",
    "auth",
    "private",
    "access",
)


# ── Tool implementation ───────────────────────────────────────────────────────

class SystemTool(BaseTool):
    """
    Read-only system information queries dispatched by ``operation``.

    Uses only the Python standard library (os, platform, shutil, sys).
    No third-party dependencies, no subprocess, no write operations.

    Registry key:  ``"system_tool"``
    Dispatch key:  ``"operation"``

    Example::

        tool = SystemTool()

        result = tool.execute({"operation": "platform_info"})
        assert result.success is True
        assert "system" in result.output   # e.g. {"system": "Linux", ...}

        result = tool.execute({"operation": "disk_info", "path": "/"})
        assert result.success is True
        assert result.output["total_bytes"] > 0
    """

    # ── ToolPort properties ───────────────────────────────────────────────

    @property
    def name(self) -> str:
        return "system_tool"

    @property
    def description(self) -> str:
        return (
            "Query read-only system information: OS platform details, Python "
            "runtime version, hostname, current working directory, disk usage, "
            "current process stats, system uptime, and individual environment "
            "variables (sensitive names are blocked). No write or exec access."
        )

    # ── BaseTool implementation ───────────────────────────────────────────

    def _run(self, parameters: dict[str, Any]) -> ToolResult:
        """
        Dispatch to the requested system information operation.

        Args:
            parameters: Must contain an ``operation`` key.  Additional keys
                        are operation-specific.  Unknown keys are ignored.

        Returns:
            ToolResult — always.  ``success=False`` for unknown, missing, or
            blank operations; bad parameter types; OS-level errors; and
            denied environment variable names.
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

        if operation == "platform_info":
            return self._platform_info()
        if operation == "python_version":
            return self._python_version()
        if operation == "hostname":
            return self._hostname()
        if operation == "cwd":
            return self._cwd()
        if operation == "disk_info":
            return self._disk_info(parameters)
        if operation == "process_info":
            return self._process_info()
        if operation == "uptime":
            return self._uptime()
        # operation == "environment_variable" — only remaining branch
        return self._environment_variable(parameters)

    # ── Operation handlers ────────────────────────────────────────────────

    def _platform_info(self) -> ToolResult:
        """
        Return OS platform details.

        Returns:
            ToolResult(success=True, output=dict) always.
        """
        info = {
            "system":    platform.system(),
            "release":   platform.release(),
            "version":   platform.version(),
            "machine":   platform.machine(),
            "processor": platform.processor(),
        }

        log.debug("system_tool_platform_info", **info)

        return ToolResult(
            success=True,
            output=info,
            metadata={"operation": "platform_info"},
        )

    def _python_version(self) -> ToolResult:
        """
        Return Python runtime version details.

        Returns:
            ToolResult(success=True, output=dict) always.
        """
        vi = sys.version_info
        info = {
            "version":        platform.python_version(),
            "implementation": platform.python_implementation(),
            "version_info":   [vi.major, vi.minor, vi.micro],
        }

        log.debug(
            "system_tool_python_version",
            version=info["version"],
            implementation=info["implementation"],
        )

        return ToolResult(
            success=True,
            output=info,
            metadata={"operation": "python_version"},
        )

    def _hostname(self) -> ToolResult:
        """
        Return the machine's network hostname.

        Returns:
            ToolResult(success=True, output=str) on success.
            ToolResult(success=False, error=...) if the OS refuses the call.
        """
        try:
            hostname: str = platform.node()
        except OSError as exc:
            return ToolResult(
                success=False,
                error=f"Failed to retrieve hostname: {exc}",
                metadata={"operation": "hostname"},
            )

        log.debug("system_tool_hostname", hostname=hostname)

        return ToolResult(
            success=True,
            output=hostname,
            metadata={"operation": "hostname"},
        )

    def _cwd(self) -> ToolResult:
        """
        Return the current working directory of the process.

        Returns:
            ToolResult(success=True, output=str) on success.
            ToolResult(success=False, error=...) if the directory has been
            deleted since the process started (rare but possible).
        """
        try:
            cwd: str = os.getcwd()
        except OSError as exc:
            return ToolResult(
                success=False,
                error=f"Failed to retrieve working directory: {exc}",
                metadata={"operation": "cwd"},
            )

        log.debug("system_tool_cwd", cwd=cwd)

        return ToolResult(
            success=True,
            output=cwd,
            metadata={"operation": "cwd"},
        )

    def _disk_info(self, parameters: dict[str, Any]) -> ToolResult:
        """
        Return disk usage statistics for a path.

        Args:
            parameters: Optional ``path`` key (str).  Defaults to cwd.

        Returns:
            ToolResult(success=True, output=dict) on success.
            ToolResult(success=False, error=...) on bad type, non-existent
            path, or OS permission error.
        """
        raw_path = parameters.get("path", None)

        # Default to current working directory when path is omitted.
        if raw_path is None:
            try:
                raw_path = os.getcwd()
            except OSError as exc:
                return ToolResult(
                    success=False,
                    error=f"Could not determine default path (cwd error): {exc}",
                    metadata={"operation": "disk_info"},
                )

        if not isinstance(raw_path, str):
            return ToolResult(
                success=False,
                error=(
                    f"'path' must be a string, got {type(raw_path).__name__!r}."
                ),
                metadata={"operation": "disk_info"},
            )

        path_str = raw_path.strip()
        if not path_str:
            return ToolResult(
                success=False,
                error="'path' must not be an empty string.",
                metadata={"operation": "disk_info"},
            )

        # Verify existence before calling disk_usage to give a clear error.
        if not os.path.exists(path_str):
            return ToolResult(
                success=False,
                error=f"Path does not exist: {path_str!r}",
                metadata={"operation": "disk_info", "path": path_str},
            )

        try:
            usage = shutil.disk_usage(path_str)
        except (OSError, PermissionError) as exc:
            return ToolResult(
                success=False,
                error=f"Failed to retrieve disk usage for {path_str!r}: {exc}",
                metadata={"operation": "disk_info", "path": path_str},
            )

        used_percent = (usage.used / usage.total * 100.0) if usage.total > 0 else 0.0

        info = {
            "path":         path_str,
            "total_bytes":  usage.total,
            "used_bytes":   usage.used,
            "free_bytes":   usage.free,
            "used_percent": round(used_percent, 2),
        }

        log.debug(
            "system_tool_disk_info",
            path=path_str,
            total_bytes=usage.total,
            free_bytes=usage.free,
            used_percent=info["used_percent"],
        )

        return ToolResult(
            success=True,
            output=info,
            metadata={"operation": "disk_info", "path": path_str},
        )

    def _process_info(self) -> ToolResult:
        """
        Return resource information for the current PAIOS process.

        Memory (rss_bytes) is sourced from the OS resource accounting layer
        via the ``resource`` module on Unix, or from Windows process memory
        counters via ``ctypes`` on Windows.  On platforms where neither is
        available the field is returned as -1.

        Returns:
            ToolResult(success=True, output=dict) always.
        """
        pid: int = os.getpid()
        executable: str = sys.executable
        cpu_count: int = os.cpu_count() or 0
        rss_bytes: int = _get_rss_bytes()

        info = {
            "pid":        pid,
            "executable": executable,
            "rss_bytes":  rss_bytes,
            "cpu_count":  cpu_count,
        }

        log.debug(
            "system_tool_process_info",
            pid=pid,
            rss_bytes=rss_bytes,
            cpu_count=cpu_count,
        )

        return ToolResult(
            success=True,
            output=info,
            metadata={"operation": "process_info", "pid": pid},
        )

    def _uptime(self) -> ToolResult:
        """
        Return system uptime since last boot.

        Strategy (stdlib only, no psutil):
            Linux / Android — read /proc/uptime (first field is uptime seconds).
            Windows         — call ctypes.windll.kernel32.GetTickCount64() / 1000.
            Other           — return failure (no reliable cross-platform stdlib).

        Returns:
            ToolResult(success=True, output=dict) on supported platforms.
            ToolResult(success=False, error=...) on unsupported platforms or
            if the OS call fails.
        """
        uptime_seconds: float | None = _get_uptime_seconds()

        if uptime_seconds is None:
            current_os = platform.system()
            return ToolResult(
                success=False,
                error=(
                    f"System uptime is not available on {current_os!r}. "
                    "Supported platforms: Linux, Windows."
                ),
                metadata={"operation": "uptime", "platform": current_os},
            )

        human = _seconds_to_human(uptime_seconds)

        log.debug(
            "system_tool_uptime",
            uptime_seconds=uptime_seconds,
            uptime_human=human,
        )

        return ToolResult(
            success=True,
            output={
                "uptime_seconds": uptime_seconds,
                "uptime_human":   human,
            },
            metadata={"operation": "uptime", "uptime_seconds": uptime_seconds},
        )

    def _environment_variable(self, parameters: dict[str, Any]) -> ToolResult:
        """
        Read a single named environment variable.

        Refuses names that contain any deny-list substring (case-insensitive)
        to prevent accidental credential leakage via log output.

        Args:
            parameters: Must contain a ``name`` key (str).

        Returns:
            ToolResult(success=True, output=str) if the variable exists and
            its name passes the deny-list check.
            ToolResult(success=False, error=...) if ``name`` is missing, is
            the wrong type, is on the deny-list, or is not set.
        """
        name = parameters.get("name", None)

        # ── Validate name ──────────────────────────────────────────────────

        if name is None:
            return ToolResult(
                success=False,
                error=(
                    "Missing required parameter 'name': "
                    "the environment variable name to read."
                ),
                metadata={"operation": "environment_variable"},
            )

        if not isinstance(name, str):
            return ToolResult(
                success=False,
                error=(
                    f"'name' must be a string, got {type(name).__name__!r}."
                ),
                metadata={"operation": "environment_variable"},
            )

        name_stripped = name.strip()

        if not name_stripped:
            return ToolResult(
                success=False,
                error="'name' must not be an empty string.",
                metadata={"operation": "environment_variable"},
            )

        # ── Deny-list check ────────────────────────────────────────────────

        name_lower = name_stripped.lower()
        for blocked in _ENV_DENY_SUBSTRINGS:
            if blocked in name_lower:
                return ToolResult(
                    success=False,
                    error=(
                        f"Reading environment variable {name_stripped!r} is not "
                        f"permitted: the name contains a blocked substring "
                        f"({blocked!r}). This guard prevents accidental "
                        "credential leakage."
                    ),
                    metadata={
                        "operation": "environment_variable",
                        "name": name_stripped,
                        "blocked_by": blocked,
                    },
                )

        # ── Lookup ─────────────────────────────────────────────────────────

        value: str | None = os.environ.get(name_stripped)
        found: bool = value is not None

        if not found:
            return ToolResult(
                success=False,
                error=f"Environment variable {name_stripped!r} is not set.",
                metadata={
                    "operation": "environment_variable",
                    "name": name_stripped,
                    "found": False,
                },
            )

        log.debug(
            "system_tool_env_var",
            name=name_stripped,
            found=True,
            # Value itself is intentionally NOT logged (may contain semi-sensitive data).
        )

        return ToolResult(
            success=True,
            output=value,
            metadata={
                "operation": "environment_variable",
                "name": name_stripped,
                "found": True,
            },
        )


# ── Module-level helpers (pure functions, no side effects) ────────────────────

def _get_rss_bytes() -> int:
    """
    Return the resident set size (RAM actually held) of the current process
    in bytes using only the standard library.

    Returns -1 if no platform-specific method is available.
    """
    system = platform.system()

    if system in ("Linux", "Darwin"):
        try:
            import resource as _resource
            rss = _resource.getrusage(_resource.RUSAGE_SELF).ru_maxrss
            # Linux: ru_maxrss is in KiB.  macOS: it is in bytes.
            if system == "Linux":
                return rss * 1024
            return rss
        except (ImportError, OSError):
            pass

    if system == "Windows":
        try:
            import ctypes
            import ctypes.wintypes

            class _PROCESS_MEMORY_COUNTERS(ctypes.Structure):
                _fields_ = [
                    ("cb",                         ctypes.wintypes.DWORD),
                    ("PageFaultCount",             ctypes.wintypes.DWORD),
                    ("PeakWorkingSetSize",         ctypes.c_size_t),
                    ("WorkingSetSize",             ctypes.c_size_t),
                    ("QuotaPeakPagedPoolUsage",    ctypes.c_size_t),
                    ("QuotaPagedPoolUsage",        ctypes.c_size_t),
                    ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
                    ("QuotaNonPagedPoolUsage",     ctypes.c_size_t),
                    ("PagefileUsage",              ctypes.c_size_t),
                    ("PeakPagefileUsage",          ctypes.c_size_t),
                ]

            pmc = _PROCESS_MEMORY_COUNTERS()
            pmc.cb = ctypes.sizeof(pmc)
            psapi = ctypes.windll.psapi  # type: ignore[attr-defined]
            handle = ctypes.windll.kernel32.GetCurrentProcess()  # type: ignore[attr-defined]
            if psapi.GetProcessMemoryInfo(handle, ctypes.byref(pmc), pmc.cb):
                return pmc.WorkingSetSize
        except (ImportError, OSError, AttributeError):
            pass

    return -1


def _get_uptime_seconds() -> float | None:
    """
    Return system uptime in seconds using only the standard library.

    Returns None on unsupported platforms or on read failure.
    """
    system = platform.system()

    if system == "Linux":
        try:
            with open("/proc/uptime") as fh:
                return float(fh.read().split()[0])
        except (OSError, ValueError):
            return None

    if system == "Windows":
        try:
            import ctypes
            ticks: int = ctypes.windll.kernel32.GetTickCount64()  # type: ignore[attr-defined]
            return ticks / 1000.0
        except (ImportError, OSError, AttributeError):
            return None

    return None


def _seconds_to_human(seconds: float) -> str:
    """
    Convert a duration in seconds to a compact human-readable string.

    Examples::
        86400.0  → "1d 0h 0m 0s"
        3661.5   → "1h 1m 1s"
        59.9     → "59s"
        0.0      → "0s"
    """
    total = int(seconds)
    days, remainder = divmod(total, 86_400)
    hours, remainder = divmod(remainder, 3_600)
    minutes, secs = divmod(remainder, 60)

    parts: list[str] = []
    if days:
        parts.append(f"{days}d")
    if hours or days:
        parts.append(f"{hours}h")
    if minutes or hours or days:
        parts.append(f"{minutes}m")
    parts.append(f"{secs}s")

    return " ".join(parts)
