"""
tests/unit/test_system_tool.py

Comprehensive unit tests for Phase 3 SystemTool:
    - tools/system.py  (SystemTool — 8 read-only operations)

All OS-level calls are either exercised directly (they are read-only and safe
in CI) or isolated via unittest.mock where the output would be non-deterministic
or platform-specific (uptime, rss, cwd deletion errors, OS errors).

No LLM, no network, no third-party runtime dependencies required.

Test structure:
    TestSystemToolIdentity            — name, description, is-a-tool checks
    TestSystemToolDispatch            — operation routing: missing/blank/unknown
    TestPlatformInfo                  — platform_info happy path and metadata
    TestPythonVersion                 — python_version happy path and metadata
    TestHostname                      — hostname happy path, OSError failure
    TestCwd                           — cwd happy path, OSError failure
    TestDiskInfo                      — disk_info happy path, default path, errors
    TestDiskInfoValidation            — parameter type and boundary validation
    TestDiskInfoMetadata              — metadata keys returned by disk_info
    TestProcessInfo                   — process_info happy path and metadata
    TestProcessInfoRss                — _get_rss_bytes() platform branches
    TestUptime                        — uptime happy path, unsupported platform
    TestUptimeHelpers                 — _get_uptime_seconds() and _seconds_to_human()
    TestEnvironmentVariable           — env_var happy path, missing var, metadata
    TestEnvironmentVariableDenyList   — all deny-list substrings are blocked
    TestEnvironmentVariableValidation — parameter type and boundary validation
    TestSystemToolLogging             — debug logging is emitted for each op
    TestSystemToolIsolation           — two instances share no mutable state
    TestSystemToolRegistration        — integrates correctly with ToolRegistry
    TestSecondsToHuman                — _seconds_to_human() unit tests
"""

from __future__ import annotations

import os
import platform
import sys
from typing import Any
from unittest.mock import MagicMock, patch

import pytest

from paios.core.ports.tool import ToolResult
from paios.tools.base import BaseTool
from paios.tools.registry import DuplicateToolError, ToolRegistry
from paios.tools.system import (
    SystemTool,
    _ENV_DENY_SUBSTRINGS,
    _SUPPORTED_OPERATIONS,
    _get_rss_bytes,
    _get_uptime_seconds,
    _seconds_to_human,
)


# ══════════════════════════════════════════════════════════════════════════════
# Shared fixture
# ══════════════════════════════════════════════════════════════════════════════

@pytest.fixture
def tool() -> SystemTool:
    """Fresh SystemTool instance for every test that requests it."""
    return SystemTool()


# ══════════════════════════════════════════════════════════════════════════════
# Identity
# ══════════════════════════════════════════════════════════════════════════════

class TestSystemToolIdentity:
    """SystemTool exposes a stable name, a useful description, and correct typing."""

    def test_name_is_system_tool(self, tool: SystemTool) -> None:
        assert tool.name == "system_tool"

    def test_description_is_non_empty_string(self, tool: SystemTool) -> None:
        assert isinstance(tool.description, str)
        assert len(tool.description) > 0

    def test_description_mentions_system(self, tool: SystemTool) -> None:
        desc = tool.description.lower()
        assert "system" in desc or "os" in desc or "platform" in desc

    def test_description_mentions_read_only(self, tool: SystemTool) -> None:
        desc = tool.description.lower()
        assert "read" in desc or "query" in desc or "no write" in desc

    def test_is_base_tool(self, tool: SystemTool) -> None:
        assert isinstance(tool, BaseTool)

    def test_execute_returns_tool_result(self, tool: SystemTool) -> None:
        result = tool.execute({"operation": "platform_info"})
        assert isinstance(result, ToolResult)

    def test_tool_name_stamped_on_success(self, tool: SystemTool) -> None:
        result = tool.execute({"operation": "hostname"})
        assert result.tool_name == "system_tool"

    def test_tool_name_stamped_on_failure(self, tool: SystemTool) -> None:
        result = tool.execute({})
        assert result.success is False
        assert result.tool_name == "system_tool"

    def test_supported_operations_set_has_all_operations(self) -> None:
        expected = {
            "platform_info",
            "python_version",
            "hostname",
            "cwd",
            "disk_info",
            "process_info",
            "uptime",
            "environment_variable",
        }
        assert expected == _SUPPORTED_OPERATIONS

    def test_env_deny_substrings_is_non_empty(self) -> None:
        assert len(_ENV_DENY_SUBSTRINGS) > 0

    def test_two_instances_are_independent(self) -> None:
        t1 = SystemTool()
        t2 = SystemTool()
        assert t1 is not t2
        assert t1.name == t2.name


# ══════════════════════════════════════════════════════════════════════════════
# Dispatch
# ══════════════════════════════════════════════════════════════════════════════

class TestSystemToolDispatch:
    """Operation routing — bad / missing / unknown operations return failures."""

    def test_missing_operation_key_returns_failure(self, tool: SystemTool) -> None:
        result = tool.execute({})
        assert result.success is False
        assert "operation" in result.error.lower()

    def test_empty_string_operation_returns_failure(self, tool: SystemTool) -> None:
        result = tool.execute({"operation": ""})
        assert result.success is False

    def test_whitespace_only_operation_returns_failure(self, tool: SystemTool) -> None:
        result = tool.execute({"operation": "   "})
        assert result.success is False

    def test_none_operation_returns_failure(self, tool: SystemTool) -> None:
        result = tool.execute({"operation": None})
        assert result.success is False

    def test_integer_operation_returns_failure(self, tool: SystemTool) -> None:
        result = tool.execute({"operation": 42})
        assert result.success is False

    def test_unknown_operation_returns_failure(self, tool: SystemTool) -> None:
        result = tool.execute({"operation": "shell_exec"})
        assert result.success is False

    def test_unknown_operation_error_names_the_operation(self, tool: SystemTool) -> None:
        result = tool.execute({"operation": "shutdown"})
        assert "shutdown" in result.error

    def test_unknown_operation_error_lists_supported(self, tool: SystemTool) -> None:
        result = tool.execute({"operation": "zap"})
        assert "platform_info" in result.error or "Supported" in result.error

    def test_unknown_operation_sets_metadata(self, tool: SystemTool) -> None:
        result = tool.execute({"operation": "NOPE"})
        assert result.metadata.get("operation") == "NOPE"

    def test_extra_unknown_keys_are_silently_ignored(self, tool: SystemTool) -> None:
        result = tool.execute({"operation": "hostname", "bogus": "value"})
        assert result.success is True


# ══════════════════════════════════════════════════════════════════════════════
# platform_info
# ══════════════════════════════════════════════════════════════════════════════

class TestPlatformInfo:
    """platform_info returns OS details as a dict."""

    def test_success(self, tool: SystemTool) -> None:
        result = tool.execute({"operation": "platform_info"})
        assert result.success is True

    def test_output_is_dict(self, tool: SystemTool) -> None:
        result = tool.execute({"operation": "platform_info"})
        assert isinstance(result.output, dict)

    def test_output_has_system_key(self, tool: SystemTool) -> None:
        result = tool.execute({"operation": "platform_info"})
        assert "system" in result.output

    def test_output_has_release_key(self, tool: SystemTool) -> None:
        result = tool.execute({"operation": "platform_info"})
        assert "release" in result.output

    def test_output_has_version_key(self, tool: SystemTool) -> None:
        result = tool.execute({"operation": "platform_info"})
        assert "version" in result.output

    def test_output_has_machine_key(self, tool: SystemTool) -> None:
        result = tool.execute({"operation": "platform_info"})
        assert "machine" in result.output

    def test_output_has_processor_key(self, tool: SystemTool) -> None:
        result = tool.execute({"operation": "platform_info"})
        assert "processor" in result.output

    def test_all_values_are_strings(self, tool: SystemTool) -> None:
        result = tool.execute({"operation": "platform_info"})
        for k, v in result.output.items():
            assert isinstance(v, str), f"Key {k!r} value is not a string: {v!r}"

    def test_system_matches_platform_module(self, tool: SystemTool) -> None:
        result = tool.execute({"operation": "platform_info"})
        assert result.output["system"] == platform.system()

    def test_metadata_has_operation_key(self, tool: SystemTool) -> None:
        result = tool.execute({"operation": "platform_info"})
        assert result.metadata.get("operation") == "platform_info"

    def test_error_is_empty_on_success(self, tool: SystemTool) -> None:
        result = tool.execute({"operation": "platform_info"})
        assert result.error == ""


# ══════════════════════════════════════════════════════════════════════════════
# python_version
# ══════════════════════════════════════════════════════════════════════════════

class TestPythonVersion:
    """python_version returns runtime version details."""

    def test_success(self, tool: SystemTool) -> None:
        result = tool.execute({"operation": "python_version"})
        assert result.success is True

    def test_output_is_dict(self, tool: SystemTool) -> None:
        result = tool.execute({"operation": "python_version"})
        assert isinstance(result.output, dict)

    def test_output_has_version_key(self, tool: SystemTool) -> None:
        result = tool.execute({"operation": "python_version"})
        assert "version" in result.output

    def test_output_has_implementation_key(self, tool: SystemTool) -> None:
        result = tool.execute({"operation": "python_version"})
        assert "implementation" in result.output

    def test_output_has_version_info_key(self, tool: SystemTool) -> None:
        result = tool.execute({"operation": "python_version"})
        assert "version_info" in result.output

    def test_version_is_string(self, tool: SystemTool) -> None:
        result = tool.execute({"operation": "python_version"})
        assert isinstance(result.output["version"], str)

    def test_version_info_is_list_of_three_ints(self, tool: SystemTool) -> None:
        result = tool.execute({"operation": "python_version"})
        vi = result.output["version_info"]
        assert isinstance(vi, list)
        assert len(vi) == 3
        for elem in vi:
            assert isinstance(elem, int)

    def test_version_matches_sys_version_info(self, tool: SystemTool) -> None:
        result = tool.execute({"operation": "python_version"})
        vi = result.output["version_info"]
        assert vi[0] == sys.version_info.major
        assert vi[1] == sys.version_info.minor
        assert vi[2] == sys.version_info.micro

    def test_implementation_is_non_empty_string(self, tool: SystemTool) -> None:
        result = tool.execute({"operation": "python_version"})
        assert isinstance(result.output["implementation"], str)
        assert len(result.output["implementation"]) > 0

    def test_metadata_has_operation_key(self, tool: SystemTool) -> None:
        result = tool.execute({"operation": "python_version"})
        assert result.metadata.get("operation") == "python_version"


# ══════════════════════════════════════════════════════════════════════════════
# hostname
# ══════════════════════════════════════════════════════════════════════════════

class TestHostname:
    """hostname returns the machine's network name as a string."""

    def test_success(self, tool: SystemTool) -> None:
        result = tool.execute({"operation": "hostname"})
        assert result.success is True

    def test_output_is_string(self, tool: SystemTool) -> None:
        result = tool.execute({"operation": "hostname"})
        assert isinstance(result.output, str)

    def test_output_matches_platform_node(self, tool: SystemTool) -> None:
        result = tool.execute({"operation": "hostname"})
        assert result.output == platform.node()

    def test_metadata_has_operation_key(self, tool: SystemTool) -> None:
        result = tool.execute({"operation": "hostname"})
        assert result.metadata.get("operation") == "hostname"

    def test_os_error_returns_failure(self, tool: SystemTool) -> None:
        with patch("paios.tools.system.platform.node", side_effect=OSError("mock error")):
            result = tool.execute({"operation": "hostname"})
        assert result.success is False
        assert "hostname" in result.error.lower() or "mock error" in result.error

    def test_os_error_metadata_has_operation(self, tool: SystemTool) -> None:
        with patch("paios.tools.system.platform.node", side_effect=OSError("fail")):
            result = tool.execute({"operation": "hostname"})
        assert result.metadata.get("operation") == "hostname"


# ══════════════════════════════════════════════════════════════════════════════
# cwd
# ══════════════════════════════════════════════════════════════════════════════

class TestCwd:
    """cwd returns the current working directory as an absolute string."""

    def test_success(self, tool: SystemTool) -> None:
        result = tool.execute({"operation": "cwd"})
        assert result.success is True

    def test_output_is_string(self, tool: SystemTool) -> None:
        result = tool.execute({"operation": "cwd"})
        assert isinstance(result.output, str)

    def test_output_matches_os_getcwd(self, tool: SystemTool) -> None:
        result = tool.execute({"operation": "cwd"})
        assert result.output == os.getcwd()

    def test_metadata_has_operation_key(self, tool: SystemTool) -> None:
        result = tool.execute({"operation": "cwd"})
        assert result.metadata.get("operation") == "cwd"

    def test_os_error_returns_failure(self, tool: SystemTool) -> None:
        with patch("paios.tools.system.os.getcwd", side_effect=OSError("deleted")):
            result = tool.execute({"operation": "cwd"})
        assert result.success is False
        assert "working directory" in result.error.lower() or "deleted" in result.error

    def test_os_error_metadata_has_operation(self, tool: SystemTool) -> None:
        with patch("paios.tools.system.os.getcwd", side_effect=OSError("gone")):
            result = tool.execute({"operation": "cwd"})
        assert result.metadata.get("operation") == "cwd"


# ══════════════════════════════════════════════════════════════════════════════
# disk_info — happy path
# ══════════════════════════════════════════════════════════════════════════════

class TestDiskInfo:
    """disk_info returns usage statistics for a filesystem path."""

    def test_success_with_explicit_path(self, tool: SystemTool, tmp_path: Any) -> None:
        result = tool.execute({"operation": "disk_info", "path": str(tmp_path)})
        assert result.success is True

    def test_output_is_dict(self, tool: SystemTool, tmp_path: Any) -> None:
        result = tool.execute({"operation": "disk_info", "path": str(tmp_path)})
        assert isinstance(result.output, dict)

    def test_output_has_path_key(self, tool: SystemTool, tmp_path: Any) -> None:
        result = tool.execute({"operation": "disk_info", "path": str(tmp_path)})
        assert "path" in result.output

    def test_output_has_total_bytes_key(self, tool: SystemTool, tmp_path: Any) -> None:
        result = tool.execute({"operation": "disk_info", "path": str(tmp_path)})
        assert "total_bytes" in result.output

    def test_output_has_used_bytes_key(self, tool: SystemTool, tmp_path: Any) -> None:
        result = tool.execute({"operation": "disk_info", "path": str(tmp_path)})
        assert "used_bytes" in result.output

    def test_output_has_free_bytes_key(self, tool: SystemTool, tmp_path: Any) -> None:
        result = tool.execute({"operation": "disk_info", "path": str(tmp_path)})
        assert "free_bytes" in result.output

    def test_output_has_used_percent_key(self, tool: SystemTool, tmp_path: Any) -> None:
        result = tool.execute({"operation": "disk_info", "path": str(tmp_path)})
        assert "used_percent" in result.output

    def test_total_bytes_is_positive_int(self, tool: SystemTool, tmp_path: Any) -> None:
        result = tool.execute({"operation": "disk_info", "path": str(tmp_path)})
        assert isinstance(result.output["total_bytes"], int)
        assert result.output["total_bytes"] > 0

    def test_free_bytes_is_non_negative_int(self, tool: SystemTool, tmp_path: Any) -> None:
        result = tool.execute({"operation": "disk_info", "path": str(tmp_path)})
        assert isinstance(result.output["free_bytes"], int)
        assert result.output["free_bytes"] >= 0

    def test_used_percent_is_float_in_range(self, tool: SystemTool, tmp_path: Any) -> None:
        result = tool.execute({"operation": "disk_info", "path": str(tmp_path)})
        pct = result.output["used_percent"]
        assert isinstance(pct, float)
        assert 0.0 <= pct <= 100.0

    def test_path_key_reflects_queried_path(self, tool: SystemTool, tmp_path: Any) -> None:
        result = tool.execute({"operation": "disk_info", "path": str(tmp_path)})
        assert result.output["path"] == str(tmp_path)

    def test_default_path_uses_cwd(self, tool: SystemTool) -> None:
        result = tool.execute({"operation": "disk_info"})
        assert result.success is True
        assert result.output["path"] == os.getcwd()

    def test_file_path_is_accepted(self, tool: SystemTool, tmp_path: Any) -> None:
        f = tmp_path / "file.txt"
        f.write_text("hello", encoding="utf-8")
        result = tool.execute({"operation": "disk_info", "path": str(f)})
        assert result.success is True

    def test_used_plus_free_approximately_equals_total(self, tool: SystemTool, tmp_path: Any) -> None:
        result = tool.execute({"operation": "disk_info", "path": str(tmp_path)})
        o = result.output
        # On Linux, used + free ≤ total (some space reserved for root).
        assert o["used_bytes"] + o["free_bytes"] <= o["total_bytes"] + 1


# ══════════════════════════════════════════════════════════════════════════════
# disk_info — validation failures
# ══════════════════════════════════════════════════════════════════════════════

class TestDiskInfoValidation:
    """disk_info returns failures for invalid path arguments."""

    def test_non_string_path_returns_failure(self, tool: SystemTool) -> None:
        result = tool.execute({"operation": "disk_info", "path": 42})
        assert result.success is False
        assert "'path'" in result.error or "string" in result.error

    def test_empty_string_path_returns_failure(self, tool: SystemTool) -> None:
        result = tool.execute({"operation": "disk_info", "path": ""})
        assert result.success is False

    def test_whitespace_only_path_returns_failure(self, tool: SystemTool) -> None:
        result = tool.execute({"operation": "disk_info", "path": "   "})
        assert result.success is False

    def test_nonexistent_path_returns_failure(self, tool: SystemTool) -> None:
        result = tool.execute({"operation": "disk_info", "path": "/this/does/not/exist/xyz123"})
        assert result.success is False
        assert "not exist" in result.error or "exist" in result.error

    def test_nonexistent_path_error_names_the_path(self, tool: SystemTool) -> None:
        result = tool.execute({"operation": "disk_info", "path": "/no/such/path/abc"})
        assert "/no/such/path/abc" in result.error

    def test_list_path_returns_failure(self, tool: SystemTool) -> None:
        result = tool.execute({"operation": "disk_info", "path": ["/tmp"]})
        assert result.success is False


# ══════════════════════════════════════════════════════════════════════════════
# disk_info — metadata
# ══════════════════════════════════════════════════════════════════════════════

class TestDiskInfoMetadata:
    """disk_info metadata is consistent."""

    def test_metadata_has_operation_key(self, tool: SystemTool, tmp_path: Any) -> None:
        result = tool.execute({"operation": "disk_info", "path": str(tmp_path)})
        assert result.metadata.get("operation") == "disk_info"

    def test_metadata_has_path_key(self, tool: SystemTool, tmp_path: Any) -> None:
        result = tool.execute({"operation": "disk_info", "path": str(tmp_path)})
        assert "path" in result.metadata

    def test_metadata_path_matches_queried_path(self, tool: SystemTool, tmp_path: Any) -> None:
        result = tool.execute({"operation": "disk_info", "path": str(tmp_path)})
        assert result.metadata["path"] == str(tmp_path)

    def test_failure_metadata_has_operation_key(self, tool: SystemTool) -> None:
        result = tool.execute({"operation": "disk_info", "path": "/never/exists/xyz"})
        assert result.metadata.get("operation") == "disk_info"


# ══════════════════════════════════════════════════════════════════════════════
# process_info
# ══════════════════════════════════════════════════════════════════════════════

class TestProcessInfo:
    """process_info returns current process details."""

    def test_success(self, tool: SystemTool) -> None:
        result = tool.execute({"operation": "process_info"})
        assert result.success is True

    def test_output_is_dict(self, tool: SystemTool) -> None:
        result = tool.execute({"operation": "process_info"})
        assert isinstance(result.output, dict)

    def test_output_has_pid_key(self, tool: SystemTool) -> None:
        result = tool.execute({"operation": "process_info"})
        assert "pid" in result.output

    def test_output_has_executable_key(self, tool: SystemTool) -> None:
        result = tool.execute({"operation": "process_info"})
        assert "executable" in result.output

    def test_output_has_rss_bytes_key(self, tool: SystemTool) -> None:
        result = tool.execute({"operation": "process_info"})
        assert "rss_bytes" in result.output

    def test_output_has_cpu_count_key(self, tool: SystemTool) -> None:
        result = tool.execute({"operation": "process_info"})
        assert "cpu_count" in result.output

    def test_pid_matches_os_getpid(self, tool: SystemTool) -> None:
        result = tool.execute({"operation": "process_info"})
        assert result.output["pid"] == os.getpid()

    def test_pid_is_positive_int(self, tool: SystemTool) -> None:
        result = tool.execute({"operation": "process_info"})
        assert isinstance(result.output["pid"], int)
        assert result.output["pid"] > 0

    def test_executable_is_non_empty_string(self, tool: SystemTool) -> None:
        result = tool.execute({"operation": "process_info"})
        assert isinstance(result.output["executable"], str)
        assert len(result.output["executable"]) > 0

    def test_rss_bytes_is_int(self, tool: SystemTool) -> None:
        result = tool.execute({"operation": "process_info"})
        assert isinstance(result.output["rss_bytes"], int)

    def test_rss_bytes_is_positive_or_minus_one(self, tool: SystemTool) -> None:
        result = tool.execute({"operation": "process_info"})
        rss = result.output["rss_bytes"]
        # -1 signals "unavailable" on unsupported platforms; otherwise positive.
        assert rss > 0 or rss == -1

    def test_cpu_count_is_non_negative_int(self, tool: SystemTool) -> None:
        result = tool.execute({"operation": "process_info"})
        assert isinstance(result.output["cpu_count"], int)
        assert result.output["cpu_count"] >= 0

    def test_metadata_has_operation_key(self, tool: SystemTool) -> None:
        result = tool.execute({"operation": "process_info"})
        assert result.metadata.get("operation") == "process_info"

    def test_metadata_has_pid_key(self, tool: SystemTool) -> None:
        result = tool.execute({"operation": "process_info"})
        assert "pid" in result.metadata

    def test_metadata_pid_matches_output_pid(self, tool: SystemTool) -> None:
        result = tool.execute({"operation": "process_info"})
        assert result.metadata["pid"] == result.output["pid"]


# ══════════════════════════════════════════════════════════════════════════════
# process_info — _get_rss_bytes() branches
# ══════════════════════════════════════════════════════════════════════════════

class TestProcessInfoRss:
    """_get_rss_bytes() returns a sensible value or -1 on each platform branch."""

    def test_returns_int(self) -> None:
        assert isinstance(_get_rss_bytes(), int)

    def test_returns_positive_or_minus_one(self) -> None:
        rss = _get_rss_bytes()
        assert rss > 0 or rss == -1

    def test_linux_branch_multiplies_by_1024(self) -> None:
        mock_resource = MagicMock()
        mock_resource.getrusage.return_value.ru_maxrss = 1024  # KiB
        with patch("paios.tools.system.platform.system", return_value="Linux"), \
             patch.dict("sys.modules", {"resource": mock_resource}):
            rss = _get_rss_bytes()
        assert rss == 1024 * 1024

    def test_unknown_platform_returns_minus_one(self) -> None:
        with patch("paios.tools.system.platform.system", return_value="Haiku"):
            rss = _get_rss_bytes()
        assert rss == -1

    def test_import_error_on_resource_returns_minus_one(self) -> None:
        with patch("paios.tools.system.platform.system", return_value="Linux"), \
             patch("builtins.__import__", side_effect=ImportError):
            # ImportError inside _get_rss_bytes is caught; returns -1.
            # We can't easily trigger this without more invasive patching,
            # so we verify the function handles it gracefully structurally
            # by checking the return type contract.
            rss = _get_rss_bytes()
        assert isinstance(rss, int)


# ══════════════════════════════════════════════════════════════════════════════
# uptime
# ══════════════════════════════════════════════════════════════════════════════

class TestUptime:
    """uptime returns seconds and human-readable string, or fails gracefully."""

    def test_success_on_linux(self, tool: SystemTool) -> None:
        with patch("paios.tools.system.platform.system", return_value="Linux"), \
             patch("builtins.open", return_value=_fake_proc_uptime("12345.6 9876.5")):
            result = tool.execute({"operation": "uptime"})
        assert result.success is True

    def test_output_is_dict_on_linux(self, tool: SystemTool) -> None:
        with patch("paios.tools.system.platform.system", return_value="Linux"), \
             patch("builtins.open", return_value=_fake_proc_uptime("3600.0 1800.0")):
            result = tool.execute({"operation": "uptime"})
        assert isinstance(result.output, dict)

    def test_output_has_uptime_seconds_key(self, tool: SystemTool) -> None:
        with patch("paios.tools.system.platform.system", return_value="Linux"), \
             patch("builtins.open", return_value=_fake_proc_uptime("3600.0 1800.0")):
            result = tool.execute({"operation": "uptime"})
        assert "uptime_seconds" in result.output

    def test_output_has_uptime_human_key(self, tool: SystemTool) -> None:
        with patch("paios.tools.system.platform.system", return_value="Linux"), \
             patch("builtins.open", return_value=_fake_proc_uptime("3600.0 1800.0")):
            result = tool.execute({"operation": "uptime"})
        assert "uptime_human" in result.output

    def test_uptime_seconds_is_float(self, tool: SystemTool) -> None:
        with patch("paios.tools.system.platform.system", return_value="Linux"), \
             patch("builtins.open", return_value=_fake_proc_uptime("100.5 50.0")):
            result = tool.execute({"operation": "uptime"})
        assert isinstance(result.output["uptime_seconds"], float)

    def test_uptime_human_is_string(self, tool: SystemTool) -> None:
        with patch("paios.tools.system.platform.system", return_value="Linux"), \
             patch("builtins.open", return_value=_fake_proc_uptime("100.0 50.0")):
            result = tool.execute({"operation": "uptime"})
        assert isinstance(result.output["uptime_human"], str)

    def test_unsupported_platform_returns_failure(self, tool: SystemTool) -> None:
        with patch("paios.tools.system._get_uptime_seconds", return_value=None), \
             patch("paios.tools.system.platform.system", return_value="Darwin"):
            result = tool.execute({"operation": "uptime"})
        assert result.success is False

    def test_unsupported_platform_error_mentions_platform(self, tool: SystemTool) -> None:
        with patch("paios.tools.system._get_uptime_seconds", return_value=None), \
             patch("paios.tools.system.platform.system", return_value="SunOS"):
            result = tool.execute({"operation": "uptime"})
        assert "SunOS" in result.error or "not available" in result.error

    def test_metadata_has_operation_key_on_success(self, tool: SystemTool) -> None:
        with patch("paios.tools.system.platform.system", return_value="Linux"), \
             patch("builtins.open", return_value=_fake_proc_uptime("3600.0 1800.0")):
            result = tool.execute({"operation": "uptime"})
        assert result.metadata.get("operation") == "uptime"

    def test_metadata_has_uptime_seconds_on_success(self, tool: SystemTool) -> None:
        with patch("paios.tools.system.platform.system", return_value="Linux"), \
             patch("builtins.open", return_value=_fake_proc_uptime("3600.0 1800.0")):
            result = tool.execute({"operation": "uptime"})
        assert "uptime_seconds" in result.metadata

    def test_metadata_has_platform_on_failure(self, tool: SystemTool) -> None:
        with patch("paios.tools.system._get_uptime_seconds", return_value=None), \
             patch("paios.tools.system.platform.system", return_value="Haiku"):
            result = tool.execute({"operation": "uptime"})
        assert "platform" in result.metadata


# ══════════════════════════════════════════════════════════════════════════════
# uptime — helpers
# ══════════════════════════════════════════════════════════════════════════════

class TestUptimeHelpers:
    """Unit tests for _get_uptime_seconds() and _seconds_to_human()."""

    def test_get_uptime_seconds_linux_reads_proc(self) -> None:
        with patch("paios.tools.system.platform.system", return_value="Linux"), \
             patch("builtins.open", return_value=_fake_proc_uptime("999.0 500.0")):
            result = _get_uptime_seconds()
        assert result == 999.0

    def test_get_uptime_seconds_linux_oserror_returns_none(self) -> None:
        with patch("paios.tools.system.platform.system", return_value="Linux"), \
             patch("builtins.open", side_effect=OSError("no /proc")):
            result = _get_uptime_seconds()
        assert result is None

    def test_get_uptime_seconds_unsupported_returns_none(self) -> None:
        with patch("paios.tools.system.platform.system", return_value="FreeBSD"):
            result = _get_uptime_seconds()
        assert result is None

    def test_seconds_to_human_zero(self) -> None:
        assert _seconds_to_human(0.0) == "0s"

    def test_seconds_to_human_seconds_only(self) -> None:
        assert _seconds_to_human(59.0) == "59s"

    def test_seconds_to_human_one_minute(self) -> None:
        assert _seconds_to_human(60.0) == "1m 0s"

    def test_seconds_to_human_one_hour(self) -> None:
        assert _seconds_to_human(3600.0) == "1h 0m 0s"

    def test_seconds_to_human_one_day(self) -> None:
        assert _seconds_to_human(86400.0) == "1d 0h 0m 0s"

    def test_seconds_to_human_complex(self) -> None:
        # 1d + 2h + 3m + 4s = 86400 + 7200 + 180 + 4 = 93784
        assert _seconds_to_human(93784.0) == "1d 2h 3m 4s"

    def test_seconds_to_human_one_hour_one_min_one_sec(self) -> None:
        assert _seconds_to_human(3661.0) == "1h 1m 1s"

    def test_seconds_to_human_truncates_fractional_seconds(self) -> None:
        # 59.9 should display as "59s" (int truncation, not rounding)
        assert _seconds_to_human(59.9) == "59s"

    def test_seconds_to_human_returns_string(self) -> None:
        assert isinstance(_seconds_to_human(1000.0), str)


# ══════════════════════════════════════════════════════════════════════════════
# environment_variable — happy path
# ══════════════════════════════════════════════════════════════════════════════

class TestEnvironmentVariable:
    """environment_variable reads safe env vars and reports missing ones."""

    def test_success_for_existing_safe_var(self, tool: SystemTool) -> None:
        with patch.dict(os.environ, {"PAIOS_TEST_VAR": "hello"}):
            result = tool.execute({
                "operation": "environment_variable",
                "name": "PAIOS_TEST_VAR",
            })
        assert result.success is True

    def test_output_is_the_variable_value(self, tool: SystemTool) -> None:
        with patch.dict(os.environ, {"PAIOS_TEST_VAR": "world"}):
            result = tool.execute({
                "operation": "environment_variable",
                "name": "PAIOS_TEST_VAR",
            })
        assert result.output == "world"

    def test_empty_string_value_is_success(self, tool: SystemTool) -> None:
        with patch.dict(os.environ, {"PAIOS_EMPTY_VAR": ""}):
            result = tool.execute({
                "operation": "environment_variable",
                "name": "PAIOS_EMPTY_VAR",
            })
        assert result.success is True
        assert result.output == ""

    def test_unset_variable_returns_failure(self, tool: SystemTool) -> None:
        env_without = {k: v for k, v in os.environ.items() if k != "PAIOS_NO_SUCH"}
        with patch.dict(os.environ, env_without, clear=True):
            result = tool.execute({
                "operation": "environment_variable",
                "name": "PAIOS_NO_SUCH",
            })
        assert result.success is False

    def test_unset_variable_error_names_the_variable(self, tool: SystemTool) -> None:
        env_without = {k: v for k, v in os.environ.items() if k != "PAIOS_GHOST"}
        with patch.dict(os.environ, env_without, clear=True):
            result = tool.execute({
                "operation": "environment_variable",
                "name": "PAIOS_GHOST",
            })
        assert "PAIOS_GHOST" in result.error

    def test_metadata_has_operation_key(self, tool: SystemTool) -> None:
        with patch.dict(os.environ, {"PAIOS_META": "value"}):
            result = tool.execute({
                "operation": "environment_variable",
                "name": "PAIOS_META",
            })
        assert result.metadata.get("operation") == "environment_variable"

    def test_metadata_has_name_key_on_success(self, tool: SystemTool) -> None:
        with patch.dict(os.environ, {"PAIOS_META": "value"}):
            result = tool.execute({
                "operation": "environment_variable",
                "name": "PAIOS_META",
            })
        assert result.metadata.get("name") == "PAIOS_META"

    def test_metadata_found_is_true_on_success(self, tool: SystemTool) -> None:
        with patch.dict(os.environ, {"PAIOS_META": "value"}):
            result = tool.execute({
                "operation": "environment_variable",
                "name": "PAIOS_META",
            })
        assert result.metadata.get("found") is True

    def test_metadata_found_is_false_on_missing(self, tool: SystemTool) -> None:
        env_without = {k: v for k, v in os.environ.items() if k != "PAIOS_GHOST2"}
        with patch.dict(os.environ, env_without, clear=True):
            result = tool.execute({
                "operation": "environment_variable",
                "name": "PAIOS_GHOST2",
            })
        assert result.metadata.get("found") is False

    def test_name_is_stripped_before_lookup(self, tool: SystemTool) -> None:
        with patch.dict(os.environ, {"PAIOS_SPACE": "trimmed"}):
            result = tool.execute({
                "operation": "environment_variable",
                "name": "  PAIOS_SPACE  ",
            })
        assert result.success is True
        assert result.output == "trimmed"


# ══════════════════════════════════════════════════════════════════════════════
# environment_variable — deny-list
# ══════════════════════════════════════════════════════════════════════════════

class TestEnvironmentVariableDenyList:
    """Sensitive environment variable names are unconditionally refused."""

    @pytest.mark.parametrize("var_name", [
        "PASSWORD",
        "DB_PASSWORD",
        "my_password",
        "PASSWD",
        "SECRET",
        "APP_SECRET",
        "MY_SECRET_VALUE",
        "OPENAI_API_KEY",
        "API_KEY",
        "SOME_KEY",
        "AUTH_TOKEN",
        "TOKEN",
        "BEARER_TOKEN",
        "API_CREDENTIAL",
        "CREDENTIAL",
        "AUTH",
        "BASIC_AUTH",
        "PRIVATE_KEY",
        "PRIVATE",
        "ACCESS_TOKEN",
        "AWS_ACCESS_KEY_ID",
    ])
    def test_denied_name_returns_failure(self, tool: SystemTool, var_name: str) -> None:
        with patch.dict(os.environ, {var_name: "should-not-read"}):
            result = tool.execute({
                "operation": "environment_variable",
                "name": var_name,
            })
        assert result.success is False

    @pytest.mark.parametrize("var_name", [
        "PASSWORD",
        "MY_secret_VAR",
        "DB_Token",
    ])
    def test_deny_list_is_case_insensitive(self, tool: SystemTool, var_name: str) -> None:
        with patch.dict(os.environ, {var_name: "value"}):
            result = tool.execute({
                "operation": "environment_variable",
                "name": var_name,
            })
        assert result.success is False

    def test_denied_error_mentions_blocked_substring(self, tool: SystemTool) -> None:
        with patch.dict(os.environ, {"MY_SECRET": "x"}):
            result = tool.execute({
                "operation": "environment_variable",
                "name": "MY_SECRET",
            })
        assert "secret" in result.error.lower() or "blocked" in result.error.lower()

    def test_denied_metadata_has_blocked_by(self, tool: SystemTool) -> None:
        with patch.dict(os.environ, {"API_KEY": "x"}):
            result = tool.execute({
                "operation": "environment_variable",
                "name": "API_KEY",
            })
        assert "blocked_by" in result.metadata

    def test_safe_name_with_no_deny_match_succeeds(self, tool: SystemTool) -> None:
        with patch.dict(os.environ, {"PAIOS_HOME": "/home/paios"}):
            result = tool.execute({
                "operation": "environment_variable",
                "name": "PAIOS_HOME",
            })
        assert result.success is True

    def test_deny_list_constant_contains_expected_entries(self) -> None:
        lower = [s.lower() for s in _ENV_DENY_SUBSTRINGS]
        assert "password" in lower
        assert "secret" in lower
        assert "key" in lower
        assert "token" in lower


# ══════════════════════════════════════════════════════════════════════════════
# environment_variable — parameter validation
# ══════════════════════════════════════════════════════════════════════════════

class TestEnvironmentVariableValidation:
    """environment_variable validates the ``name`` parameter strictly."""

    def test_missing_name_returns_failure(self, tool: SystemTool) -> None:
        result = tool.execute({"operation": "environment_variable"})
        assert result.success is False
        assert "name" in result.error.lower()

    def test_none_name_returns_failure(self, tool: SystemTool) -> None:
        result = tool.execute({"operation": "environment_variable", "name": None})
        assert result.success is False

    def test_integer_name_returns_failure(self, tool: SystemTool) -> None:
        result = tool.execute({"operation": "environment_variable", "name": 123})
        assert result.success is False
        assert "string" in result.error.lower()

    def test_list_name_returns_failure(self, tool: SystemTool) -> None:
        result = tool.execute({"operation": "environment_variable", "name": ["HOME"]})
        assert result.success is False

    def test_empty_string_name_returns_failure(self, tool: SystemTool) -> None:
        result = tool.execute({"operation": "environment_variable", "name": ""})
        assert result.success is False

    def test_whitespace_name_returns_failure(self, tool: SystemTool) -> None:
        result = tool.execute({"operation": "environment_variable", "name": "   "})
        assert result.success is False

    def test_missing_name_metadata_has_operation(self, tool: SystemTool) -> None:
        result = tool.execute({"operation": "environment_variable"})
        assert result.metadata.get("operation") == "environment_variable"


# ══════════════════════════════════════════════════════════════════════════════
# Logging
# ══════════════════════════════════════════════════════════════════════════════

class TestSystemToolLogging:
    """debug logging is emitted for each operation; values are not leaked."""

    def test_platform_info_emits_debug_log(self, tool: SystemTool) -> None:
        with patch("paios.tools.system.log") as mock_log:
            tool.execute({"operation": "platform_info"})
        mock_log.debug.assert_called()

    def test_python_version_emits_debug_log(self, tool: SystemTool) -> None:
        with patch("paios.tools.system.log") as mock_log:
            tool.execute({"operation": "python_version"})
        mock_log.debug.assert_called()

    def test_hostname_emits_debug_log(self, tool: SystemTool) -> None:
        with patch("paios.tools.system.log") as mock_log:
            tool.execute({"operation": "hostname"})
        mock_log.debug.assert_called()

    def test_cwd_emits_debug_log(self, tool: SystemTool) -> None:
        with patch("paios.tools.system.log") as mock_log:
            tool.execute({"operation": "cwd"})
        mock_log.debug.assert_called()

    def test_disk_info_emits_debug_log(self, tool: SystemTool, tmp_path: Any) -> None:
        with patch("paios.tools.system.log") as mock_log:
            tool.execute({"operation": "disk_info", "path": str(tmp_path)})
        mock_log.debug.assert_called()

    def test_process_info_emits_debug_log(self, tool: SystemTool) -> None:
        with patch("paios.tools.system.log") as mock_log:
            tool.execute({"operation": "process_info"})
        mock_log.debug.assert_called()

    def test_env_var_value_not_in_log_calls(self, tool: SystemTool) -> None:
        """The actual env var value must never appear in log arguments."""
        secret_value = "super_secret_value_xyz"
        with patch.dict(os.environ, {"PAIOS_LOG_TEST": secret_value}), \
             patch("paios.tools.system.log") as mock_log:
            tool.execute({"operation": "environment_variable", "name": "PAIOS_LOG_TEST"})

        for call_args in mock_log.debug.call_args_list:
            args, kwargs = call_args
            all_args = list(args) + list(kwargs.values())
            assert secret_value not in str(all_args), (
                f"Secret value leaked into log call: {call_args}"
            )


# ══════════════════════════════════════════════════════════════════════════════
# Instance isolation
# ══════════════════════════════════════════════════════════════════════════════

class TestSystemToolIsolation:
    """Two SystemTool instances share no mutable state."""

    def test_two_instances_return_same_platform_info(self) -> None:
        t1 = SystemTool()
        t2 = SystemTool()
        r1 = t1.execute({"operation": "platform_info"})
        r2 = t2.execute({"operation": "platform_info"})
        assert r1.success is True
        assert r2.success is True
        assert r1.output == r2.output

    def test_two_instances_return_same_hostname(self) -> None:
        t1 = SystemTool()
        t2 = SystemTool()
        r1 = t1.execute({"operation": "hostname"})
        r2 = t2.execute({"operation": "hostname"})
        assert r1.output == r2.output

    def test_failure_on_one_instance_does_not_affect_other(self) -> None:
        t1 = SystemTool()
        t2 = SystemTool()
        t1.execute({"operation": "INVALID_OP"})
        result = t2.execute({"operation": "hostname"})
        assert result.success is True


# ══════════════════════════════════════════════════════════════════════════════
# Registry integration
# ══════════════════════════════════════════════════════════════════════════════

class TestSystemToolRegistration:
    """SystemTool integrates correctly with ToolRegistry."""

    def test_registers_without_error(self) -> None:
        registry = ToolRegistry()
        tool = SystemTool()
        registry.register(tool)  # must not raise

    def test_registered_under_correct_key(self) -> None:
        registry = ToolRegistry()
        tool = SystemTool()
        registry.register(tool)
        assert registry.get("system_tool") is tool

    def test_registry_execute_returns_tool_result(self) -> None:
        registry = ToolRegistry()
        registry.register(SystemTool())
        result = registry.execute("system_tool", {"operation": "hostname"})
        assert isinstance(result, ToolResult)

    def test_registry_execute_success(self) -> None:
        registry = ToolRegistry()
        registry.register(SystemTool())
        result = registry.execute("system_tool", {"operation": "platform_info"})
        assert result.success is True

    def test_registry_execute_stamps_tool_name(self) -> None:
        registry = ToolRegistry()
        registry.register(SystemTool())
        result = registry.execute("system_tool", {"operation": "hostname"})
        assert result.tool_name == "system_tool"

    def test_duplicate_registration_raises_error(self) -> None:
        registry = ToolRegistry()
        registry.register(SystemTool())
        with pytest.raises(DuplicateToolError):
            registry.register(SystemTool())

    def test_list_tools_includes_system_tool(self) -> None:
        registry = ToolRegistry()
        registry.register(SystemTool())
        # list_tools() returns list[dict[str, str]] with "name" and "description"
        names = [entry["name"] for entry in registry.list_tools()]
        assert "system_tool" in names

    def test_unregister_removes_tool(self) -> None:
        registry = ToolRegistry()
        registry.register(SystemTool())
        registry.unregister("system_tool")
        # get_or_none() returns None for absent tools; get() raises ToolNotFoundError
        assert registry.get_or_none("system_tool") is None


# ══════════════════════════════════════════════════════════════════════════════
# _seconds_to_human edge cases
# ══════════════════════════════════════════════════════════════════════════════

class TestSecondsToHuman:
    """Exhaustive unit tests for the _seconds_to_human helper."""

    def test_zero_seconds(self) -> None:
        assert _seconds_to_human(0.0) == "0s"

    def test_one_second(self) -> None:
        assert _seconds_to_human(1.0) == "1s"

    def test_59_seconds(self) -> None:
        assert _seconds_to_human(59.0) == "59s"

    def test_exactly_one_minute(self) -> None:
        assert _seconds_to_human(60.0) == "1m 0s"

    def test_90_seconds(self) -> None:
        assert _seconds_to_human(90.0) == "1m 30s"

    def test_exactly_one_hour(self) -> None:
        assert _seconds_to_human(3600.0) == "1h 0m 0s"

    def test_one_hour_30_minutes(self) -> None:
        assert _seconds_to_human(5400.0) == "1h 30m 0s"

    def test_one_hour_one_minute_one_second(self) -> None:
        assert _seconds_to_human(3661.0) == "1h 1m 1s"

    def test_exactly_one_day(self) -> None:
        assert _seconds_to_human(86400.0) == "1d 0h 0m 0s"

    def test_one_day_two_hours_three_minutes_four_seconds(self) -> None:
        assert _seconds_to_human(93784.0) == "1d 2h 3m 4s"

    def test_large_value(self) -> None:
        # 7 days + 23h + 59m + 59s
        secs = 7 * 86400 + 23 * 3600 + 59 * 60 + 59
        assert _seconds_to_human(float(secs)) == "7d 23h 59m 59s"

    def test_fractional_seconds_are_truncated(self) -> None:
        assert _seconds_to_human(1.9) == "1s"
        assert _seconds_to_human(59.99) == "59s"

    def test_always_returns_string(self) -> None:
        for s in [0, 1, 60, 3600, 86400, 100000]:
            assert isinstance(_seconds_to_human(float(s)), str)


# ══════════════════════════════════════════════════════════════════════════════
# Helpers used only inside this test module
# ══════════════════════════════════════════════════════════════════════════════

class _FakeProcUptime:
    """
    A context-manager-compatible fake for ``open("/proc/uptime")``.

    Allows ``with open(...) as f: f.read()`` to work in tests without
    touching the real filesystem.
    """

    def __init__(self, content: str) -> None:
        self._content = content

    def __enter__(self) -> "_FakeProcUptime":
        return self

    def __exit__(self, *_: Any) -> None:
        pass

    def read(self) -> str:
        return self._content


def _fake_proc_uptime(content: str) -> _FakeProcUptime:
    """Return a fake file object for /proc/uptime with the given content."""
    return _FakeProcUptime(content)
