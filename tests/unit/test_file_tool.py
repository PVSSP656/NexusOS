"""
tests/unit/test_file_tool.py

Comprehensive unit tests for Phase 3 FileTool:
    - tools/file.py  (FileTool — read_file, list_directory, path_exists, search_files)

All filesystem I/O is isolated to pytest's tmp_path fixture.
Permanent-permission tests use unittest.mock so CI never needs root.
No LLM, no network, no changes to production code.

Test structure:
    TestFileToolIdentity        — name, description, is-a-tool checks
    TestFileToolDispatch        — operation routing: missing / blank / unknown ops
    TestReadFileTool            — read_file happy path, truncation, errors
    TestReadFileToolEncoding    — encoding parameter variants and decode failures
    TestReadFileToolInvalid     — bad parameter types for read_file
    TestReadFileToolMetadata    — metadata keys returned by read_file
    TestListDirectoryTool       — list_directory happy path and options
    TestListDirectoryToolGlob   — pattern filtering (glob / rglob)
    TestListDirectoryToolErrors — missing dir, file-not-dir, bad params
    TestListDirectoryToolMeta   — metadata keys returned by list_directory
    TestPathExistsTool          — path_exists: existent and non-existent paths
    TestPathExistsToolErrors    — bad params and OS errors
    TestPathExistsToolMeta      — metadata keys returned by path_exists
    TestSearchFilesTool         — search_files happy path and options
    TestSearchFilesToolGlob     — pattern matching and files-only filtering
    TestSearchFilesToolErrors   — missing dir, file-not-dir, bad params
    TestSearchFilesToolMeta     — metadata keys returned by search_files
    TestFileToolRegistration    — integrates correctly with ToolRegistry
"""

from __future__ import annotations

import stat
import sys
from pathlib import Path
from typing import Any
from unittest.mock import MagicMock, patch

import pytest

from paios.core.ports.tool import ToolResult
from paios.tools.file import FileTool
from paios.tools.registry import ToolRegistry


# ══════════════════════════════════════════════════════════════════════════════
# Shared fixture
# ══════════════════════════════════════════════════════════════════════════════

@pytest.fixture
def tool() -> FileTool:
    """Fresh FileTool instance for every test that requests it."""
    return FileTool()


# ══════════════════════════════════════════════════════════════════════════════
# Identity
# ══════════════════════════════════════════════════════════════════════════════

class TestFileToolIdentity:
    """FileTool exposes a stable name and a useful description."""

    def test_name_is_file_tool(self, tool: FileTool) -> None:
        assert tool.name == "file_tool"

    def test_description_is_non_empty_string(self, tool: FileTool) -> None:
        assert isinstance(tool.description, str)
        assert len(tool.description) > 0

    def test_description_mentions_operations(self, tool: FileTool) -> None:
        desc = tool.description.lower()
        assert "read" in desc or "file" in desc

    def test_is_base_tool(self, tool: FileTool) -> None:
        from paios.tools.base import BaseTool
        assert isinstance(tool, BaseTool)

    def test_execute_returns_tool_result(self, tool: FileTool, tmp_path: Path) -> None:
        f = tmp_path / "hi.txt"
        f.write_text("hi", encoding="utf-8")
        result = tool.execute({"operation": "read_file", "path": str(f)})
        assert isinstance(result, ToolResult)


# ══════════════════════════════════════════════════════════════════════════════
# Dispatch
# ══════════════════════════════════════════════════════════════════════════════

class TestFileToolDispatch:
    """Operation routing — bad / missing / unknown operations return failures."""

    def test_missing_operation_key_returns_failure(self, tool: FileTool) -> None:
        result = tool.execute({})
        assert result.success is False
        assert "operation" in result.error.lower()

    def test_empty_string_operation_returns_failure(self, tool: FileTool) -> None:
        result = tool.execute({"operation": ""})
        assert result.success is False

    def test_whitespace_only_operation_returns_failure(self, tool: FileTool) -> None:
        result = tool.execute({"operation": "   "})
        assert result.success is False

    def test_non_string_operation_returns_failure(self, tool: FileTool) -> None:
        result = tool.execute({"operation": 42})
        assert result.success is False

    def test_none_operation_returns_failure(self, tool: FileTool) -> None:
        result = tool.execute({"operation": None})
        assert result.success is False

    def test_unknown_operation_returns_failure(self, tool: FileTool) -> None:
        result = tool.execute({"operation": "delete_file"})
        assert result.success is False

    def test_unknown_operation_error_contains_name(self, tool: FileTool) -> None:
        result = tool.execute({"operation": "explode"})
        assert "explode" in result.error

    def test_unknown_operation_error_lists_supported_ops(self, tool: FileTool) -> None:
        result = tool.execute({"operation": "explode"})
        assert "read_file" in result.error or "search_files" in result.error

    def test_unknown_operation_metadata_contains_operation(self, tool: FileTool) -> None:
        result = tool.execute({"operation": "bad_op"})
        assert result.metadata.get("operation") == "bad_op"

    def test_dispatch_never_raises(self, tool: FileTool) -> None:
        """execute() must never surface an exception for bad operations."""
        for bad_op in ["", "  ", None, 0, "DELETE_ALL", "read file"]:
            try:
                tool.execute({"operation": bad_op})
            except Exception as exc:
                pytest.fail(f"execute() raised for operation={bad_op!r}: {exc}")


# ══════════════════════════════════════════════════════════════════════════════
# read_file — happy path
# ══════════════════════════════════════════════════════════════════════════════

class TestReadFileTool:
    """read_file happy path: contents, encoding, truncation."""

    @pytest.fixture
    def txt(self, tmp_path: Path) -> Path:
        f = tmp_path / "notes.txt"
        f.write_text("Hello, PAIOS!", encoding="utf-8")
        return f

    def test_reads_file_contents(self, tool: FileTool, txt: Path) -> None:
        result = tool.execute({"operation": "read_file", "path": str(txt)})
        assert result.success is True
        assert result.output == "Hello, PAIOS!"

    def test_output_is_a_string(self, tool: FileTool, txt: Path) -> None:
        result = tool.execute({"operation": "read_file", "path": str(txt)})
        assert isinstance(result.output, str)

    def test_reads_multiline_file(self, tool: FileTool, tmp_path: Path) -> None:
        f = tmp_path / "multi.txt"
        f.write_text("line1\nline2\nline3\n", encoding="utf-8")
        result = tool.execute({"operation": "read_file", "path": str(f)})
        assert result.success is True
        assert "line1" in result.output
        assert "line3" in result.output

    def test_reads_empty_file(self, tool: FileTool, tmp_path: Path) -> None:
        f = tmp_path / "empty.txt"
        f.write_text("", encoding="utf-8")
        result = tool.execute({"operation": "read_file", "path": str(f)})
        assert result.success is True
        assert result.output == ""

    def test_truncates_at_max_bytes(self, tool: FileTool, tmp_path: Path) -> None:
        f = tmp_path / "big.txt"
        f.write_bytes(b"A" * 200)
        result = tool.execute({
            "operation": "read_file",
            "path": str(f),
            "max_bytes": 50,
        })
        assert result.success is True
        assert len(result.output) == 50
        assert result.metadata["truncated"] is True

    def test_not_truncated_when_file_fits(self, tool: FileTool, txt: Path) -> None:
        result = tool.execute({"operation": "read_file", "path": str(txt)})
        assert result.success is True
        assert result.metadata["truncated"] is False

    def test_max_bytes_equal_to_file_size_is_not_truncated(
        self, tool: FileTool, tmp_path: Path
    ) -> None:
        content = b"exactly"
        f = tmp_path / "exact.txt"
        f.write_bytes(content)
        result = tool.execute({
            "operation": "read_file",
            "path": str(f),
            "max_bytes": len(content),
        })
        assert result.success is True
        assert result.metadata["truncated"] is False

    def test_max_bytes_one_less_than_file_size_truncates(
        self, tool: FileTool, tmp_path: Path
    ) -> None:
        content = b"abcdefgh"
        f = tmp_path / "short.txt"
        f.write_bytes(content)
        result = tool.execute({
            "operation": "read_file",
            "path": str(f),
            "max_bytes": len(content) - 1,
        })
        assert result.success is True
        assert result.metadata["truncated"] is True

    def test_bytes_read_in_metadata_respects_truncation(
        self, tool: FileTool, tmp_path: Path
    ) -> None:
        f = tmp_path / "data.txt"
        f.write_bytes(b"X" * 100)
        result = tool.execute({
            "operation": "read_file",
            "path": str(f),
            "max_bytes": 40,
        })
        assert result.metadata["bytes_read"] == 40

    def test_bytes_read_equals_full_size_when_not_truncated(
        self, tool: FileTool, tmp_path: Path
    ) -> None:
        content = b"hello world"
        f = tmp_path / "size.txt"
        f.write_bytes(content)
        result = tool.execute({"operation": "read_file", "path": str(f)})
        assert result.metadata["bytes_read"] == len(content)

    def test_unknown_extra_keys_are_ignored(self, tool: FileTool, txt: Path) -> None:
        result = tool.execute({
            "operation": "read_file",
            "path": str(txt),
            "surprise": True,
        })
        assert result.success is True

    def test_file_not_found_returns_failure(self, tool: FileTool, tmp_path: Path) -> None:
        result = tool.execute({
            "operation": "read_file",
            "path": str(tmp_path / "ghost.txt"),
        })
        assert result.success is False
        assert "not found" in result.error.lower() or "ghost.txt" in result.error

    def test_path_is_directory_returns_failure(
        self, tool: FileTool, tmp_path: Path
    ) -> None:
        result = tool.execute({"operation": "read_file", "path": str(tmp_path)})
        assert result.success is False
        assert "not a file" in result.error.lower()

    @pytest.mark.skipif(sys.platform == "win32", reason="chmod not portable on Windows")
    def test_permission_error_returns_failure(
        self, tool: FileTool, tmp_path: Path
    ) -> None:
        f = tmp_path / "secret.txt"
        f.write_text("secret", encoding="utf-8")
        with patch.object(Path, "read_bytes", side_effect=PermissionError):
            result = tool.execute({"operation": "read_file", "path": str(f)})
        assert result.success is False
        assert "permission" in result.error.lower()

    def test_os_error_returns_failure(self, tool: FileTool, tmp_path: Path) -> None:
        f = tmp_path / "broken.txt"
        f.write_text("x", encoding="utf-8")
        with patch.object(Path, "read_bytes", side_effect=OSError("disk fail")):
            result = tool.execute({"operation": "read_file", "path": str(f)})
        assert result.success is False
        assert "disk fail" in result.error


# ══════════════════════════════════════════════════════════════════════════════
# read_file — encoding variants
# ══════════════════════════════════════════════════════════════════════════════

class TestReadFileToolEncoding:
    """Encoding parameter: latin-1, explicit utf-8, bad codec, decode errors."""

    def test_latin1_encoded_file(self, tool: FileTool, tmp_path: Path) -> None:
        f = tmp_path / "latin.txt"
        f.write_bytes("caf\xe9".encode("latin-1"))
        result = tool.execute({
            "operation": "read_file",
            "path": str(f),
            "encoding": "latin-1",
        })
        assert result.success is True
        assert "café" in result.output

    def test_explicit_utf8_encoding(self, tool: FileTool, tmp_path: Path) -> None:
        f = tmp_path / "utf8.txt"
        f.write_text("ñoño", encoding="utf-8")
        result = tool.execute({
            "operation": "read_file",
            "path": str(f),
            "encoding": "utf-8",
        })
        assert result.success is True
        assert "ñoño" in result.output

    def test_encoding_recorded_in_metadata(self, tool: FileTool, tmp_path: Path) -> None:
        f = tmp_path / "enc.txt"
        f.write_text("abc", encoding="utf-8")
        result = tool.execute({
            "operation": "read_file",
            "path": str(f),
            "encoding": "ascii",
        })
        assert result.success is True
        assert result.metadata["encoding"] == "ascii"

    def test_invalid_codec_name_returns_failure(
        self, tool: FileTool, tmp_path: Path
    ) -> None:
        f = tmp_path / "x.txt"
        f.write_bytes(b"hello")
        result = tool.execute({
            "operation": "read_file",
            "path": str(f),
            "encoding": "not-a-real-codec-xyz",
        })
        assert result.success is False

    def test_unicode_decode_error_returns_failure(
        self, tool: FileTool, tmp_path: Path
    ) -> None:
        # Raw bytes that are not valid UTF-8
        f = tmp_path / "binary.dat"
        f.write_bytes(b"\xff\xfe\x00\x01")
        result = tool.execute({
            "operation": "read_file",
            "path": str(f),
            "encoding": "utf-8",
        })
        assert result.success is False
        assert "decode" in result.error.lower() or "utf-8" in result.error.lower()


# ══════════════════════════════════════════════════════════════════════════════
# read_file — invalid parameter types
# ══════════════════════════════════════════════════════════════════════════════

class TestReadFileToolInvalid:
    """Validation of path, encoding, max_bytes parameter types."""

    def test_missing_path_returns_failure(self, tool: FileTool) -> None:
        result = tool.execute({"operation": "read_file"})
        assert result.success is False
        assert "path" in result.error.lower()

    def test_empty_path_returns_failure(self, tool: FileTool) -> None:
        result = tool.execute({"operation": "read_file", "path": ""})
        assert result.success is False
        assert "path" in result.error.lower()

    def test_whitespace_path_returns_failure(self, tool: FileTool) -> None:
        result = tool.execute({"operation": "read_file", "path": "   "})
        assert result.success is False

    def test_non_string_path_returns_failure(self, tool: FileTool) -> None:
        result = tool.execute({"operation": "read_file", "path": 123})
        assert result.success is False

    def test_none_path_returns_failure(self, tool: FileTool) -> None:
        result = tool.execute({"operation": "read_file", "path": None})
        assert result.success is False

    def test_empty_encoding_returns_failure(
        self, tool: FileTool, tmp_path: Path
    ) -> None:
        f = tmp_path / "a.txt"
        f.write_text("hi", encoding="utf-8")
        result = tool.execute({
            "operation": "read_file",
            "path": str(f),
            "encoding": "",
        })
        assert result.success is False
        assert "encoding" in result.error.lower()

    def test_non_string_encoding_returns_failure(
        self, tool: FileTool, tmp_path: Path
    ) -> None:
        f = tmp_path / "b.txt"
        f.write_text("hi", encoding="utf-8")
        result = tool.execute({
            "operation": "read_file",
            "path": str(f),
            "encoding": 8,
        })
        assert result.success is False
        assert "encoding" in result.error.lower()

    def test_float_max_bytes_returns_failure(
        self, tool: FileTool, tmp_path: Path
    ) -> None:
        f = tmp_path / "c.txt"
        f.write_text("hi", encoding="utf-8")
        result = tool.execute({
            "operation": "read_file",
            "path": str(f),
            "max_bytes": 100.0,
        })
        assert result.success is False
        assert "max_bytes" in result.error.lower()

    def test_bool_max_bytes_returns_failure(
        self, tool: FileTool, tmp_path: Path
    ) -> None:
        """bool is a subclass of int; FileTool must reject it explicitly."""
        f = tmp_path / "d.txt"
        f.write_text("hi", encoding="utf-8")
        result = tool.execute({
            "operation": "read_file",
            "path": str(f),
            "max_bytes": True,
        })
        assert result.success is False

    def test_zero_max_bytes_returns_failure(
        self, tool: FileTool, tmp_path: Path
    ) -> None:
        f = tmp_path / "e.txt"
        f.write_text("hi", encoding="utf-8")
        result = tool.execute({
            "operation": "read_file",
            "path": str(f),
            "max_bytes": 0,
        })
        assert result.success is False
        assert "positive" in result.error.lower()

    def test_negative_max_bytes_returns_failure(
        self, tool: FileTool, tmp_path: Path
    ) -> None:
        f = tmp_path / "f.txt"
        f.write_text("hi", encoding="utf-8")
        result = tool.execute({
            "operation": "read_file",
            "path": str(f),
            "max_bytes": -100,
        })
        assert result.success is False
        assert "positive" in result.error.lower()


# ══════════════════════════════════════════════════════════════════════════════
# read_file — metadata
# ══════════════════════════════════════════════════════════════════════════════

class TestReadFileToolMetadata:
    """Metadata keys populated by a successful read_file call."""

    @pytest.fixture
    def result(self, tool: FileTool, tmp_path: Path) -> ToolResult:
        f = tmp_path / "meta.txt"
        f.write_text("metadata test", encoding="utf-8")
        return tool.execute({"operation": "read_file", "path": str(f)})

    def test_metadata_operation_is_read_file(self, result: ToolResult) -> None:
        assert result.metadata["operation"] == "read_file"

    def test_metadata_contains_path(self, result: ToolResult) -> None:
        assert "path" in result.metadata

    def test_metadata_contains_bytes_read(self, result: ToolResult) -> None:
        assert "bytes_read" in result.metadata
        assert isinstance(result.metadata["bytes_read"], int)

    def test_metadata_contains_encoding(self, result: ToolResult) -> None:
        assert "encoding" in result.metadata

    def test_metadata_contains_truncated(self, result: ToolResult) -> None:
        assert "truncated" in result.metadata
        assert isinstance(result.metadata["truncated"], bool)

    def test_metadata_on_failure_contains_operation(
        self, tool: FileTool, tmp_path: Path
    ) -> None:
        result = tool.execute({
            "operation": "read_file",
            "path": str(tmp_path / "missing.txt"),
        })
        assert result.success is False
        assert result.metadata.get("operation") == "read_file"

    def test_tool_name_stamped_by_execute(
        self, tool: FileTool, tmp_path: Path
    ) -> None:
        f = tmp_path / "stamp.txt"
        f.write_text("x", encoding="utf-8")
        result = tool.execute({"operation": "read_file", "path": str(f)})
        assert result.tool_name == "file_tool"


# ══════════════════════════════════════════════════════════════════════════════
# list_directory — happy path
# ══════════════════════════════════════════════════════════════════════════════

class TestListDirectoryTool:
    """list_directory: contents, sorting, recursive flag."""

    @pytest.fixture
    def populated_dir(self, tmp_path: Path) -> Path:
        """A directory with three files and one subdirectory."""
        (tmp_path / "alpha.txt").write_text("a")
        (tmp_path / "beta.txt").write_text("b")
        (tmp_path / "gamma.py").write_text("c")
        sub = tmp_path / "subdir"
        sub.mkdir()
        (sub / "nested.txt").write_text("n")
        return tmp_path

    def test_lists_directory_entries(
        self, tool: FileTool, populated_dir: Path
    ) -> None:
        result = tool.execute({
            "operation": "list_directory",
            "path": str(populated_dir),
        })
        assert result.success is True
        assert isinstance(result.output, list)

    def test_output_contains_all_direct_children(
        self, tool: FileTool, populated_dir: Path
    ) -> None:
        result = tool.execute({
            "operation": "list_directory",
            "path": str(populated_dir),
        })
        names = [Path(p).name for p in result.output]
        assert "alpha.txt" in names
        assert "beta.txt" in names
        assert "gamma.py" in names
        assert "subdir" in names

    def test_entries_are_sorted(self, tool: FileTool, populated_dir: Path) -> None:
        result = tool.execute({
            "operation": "list_directory",
            "path": str(populated_dir),
        })
        assert result.output == sorted(result.output)

    def test_entries_are_absolute_paths(
        self, tool: FileTool, populated_dir: Path
    ) -> None:
        result = tool.execute({
            "operation": "list_directory",
            "path": str(populated_dir),
        })
        for entry in result.output:
            assert Path(entry).is_absolute()

    def test_empty_directory_returns_empty_list(
        self, tool: FileTool, tmp_path: Path
    ) -> None:
        empty = tmp_path / "empty_dir"
        empty.mkdir()
        result = tool.execute({
            "operation": "list_directory",
            "path": str(empty),
        })
        assert result.success is True
        assert result.output == []

    def test_default_not_recursive(
        self, tool: FileTool, populated_dir: Path
    ) -> None:
        result = tool.execute({
            "operation": "list_directory",
            "path": str(populated_dir),
        })
        names = [Path(p).name for p in result.output]
        assert "nested.txt" not in names

    def test_recursive_includes_nested_files(
        self, tool: FileTool, populated_dir: Path
    ) -> None:
        result = tool.execute({
            "operation": "list_directory",
            "path": str(populated_dir),
            "recursive": True,
        })
        names = [Path(p).name for p in result.output]
        assert "nested.txt" in names

    def test_recursive_false_explicit(
        self, tool: FileTool, populated_dir: Path
    ) -> None:
        result = tool.execute({
            "operation": "list_directory",
            "path": str(populated_dir),
            "recursive": False,
        })
        names = [Path(p).name for p in result.output]
        assert "nested.txt" not in names

    def test_unknown_extra_keys_are_ignored(
        self, tool: FileTool, tmp_path: Path
    ) -> None:
        result = tool.execute({
            "operation": "list_directory",
            "path": str(tmp_path),
            "surprise": "value",
        })
        assert result.success is True


# ══════════════════════════════════════════════════════════════════════════════
# list_directory — glob pattern filtering
# ══════════════════════════════════════════════════════════════════════════════

class TestListDirectoryToolGlob:
    """pattern parameter filters entries by glob."""

    @pytest.fixture
    def mixed_dir(self, tmp_path: Path) -> Path:
        (tmp_path / "a.txt").write_text("1")
        (tmp_path / "b.txt").write_text("2")
        (tmp_path / "c.py").write_text("3")
        (tmp_path / "d.md").write_text("4")
        return tmp_path

    def test_txt_pattern_returns_only_txt_files(
        self, tool: FileTool, mixed_dir: Path
    ) -> None:
        result = tool.execute({
            "operation": "list_directory",
            "path": str(mixed_dir),
            "pattern": "*.txt",
        })
        assert result.success is True
        names = [Path(p).name for p in result.output]
        assert all(n.endswith(".txt") for n in names)
        assert "c.py" not in names

    def test_py_pattern_returns_only_py_files(
        self, tool: FileTool, mixed_dir: Path
    ) -> None:
        result = tool.execute({
            "operation": "list_directory",
            "path": str(mixed_dir),
            "pattern": "*.py",
        })
        names = [Path(p).name for p in result.output]
        assert names == ["c.py"]

    def test_no_match_returns_empty_list(
        self, tool: FileTool, mixed_dir: Path
    ) -> None:
        result = tool.execute({
            "operation": "list_directory",
            "path": str(mixed_dir),
            "pattern": "*.rs",
        })
        assert result.success is True
        assert result.output == []

    def test_wildcard_matches_all(self, tool: FileTool, mixed_dir: Path) -> None:
        result = tool.execute({
            "operation": "list_directory",
            "path": str(mixed_dir),
            "pattern": "*",
        })
        assert len(result.output) == 4

    def test_recursive_glob_finds_nested_matches(
        self, tool: FileTool, tmp_path: Path
    ) -> None:
        sub = tmp_path / "sub"
        sub.mkdir()
        (tmp_path / "top.py").write_text("t")
        (sub / "deep.py").write_text("d")
        (sub / "other.txt").write_text("o")
        result = tool.execute({
            "operation": "list_directory",
            "path": str(tmp_path),
            "pattern": "*.py",
            "recursive": True,
        })
        names = [Path(p).name for p in result.output]
        assert "top.py" in names
        assert "deep.py" in names
        assert "other.txt" not in names


# ══════════════════════════════════════════════════════════════════════════════
# list_directory — errors
# ══════════════════════════════════════════════════════════════════════════════

class TestListDirectoryToolErrors:
    """Failures: missing dir, file-not-dir, bad parameter types."""

    def test_directory_not_found_returns_failure(
        self, tool: FileTool, tmp_path: Path
    ) -> None:
        result = tool.execute({
            "operation": "list_directory",
            "path": str(tmp_path / "no_such_dir"),
        })
        assert result.success is False
        assert "not found" in result.error.lower()

    def test_path_is_file_returns_failure(
        self, tool: FileTool, tmp_path: Path
    ) -> None:
        f = tmp_path / "file.txt"
        f.write_text("x")
        result = tool.execute({"operation": "list_directory", "path": str(f)})
        assert result.success is False
        assert "not a directory" in result.error.lower()

    def test_missing_path_returns_failure(self, tool: FileTool) -> None:
        result = tool.execute({"operation": "list_directory"})
        assert result.success is False
        assert "path" in result.error.lower()

    def test_empty_path_returns_failure(self, tool: FileTool) -> None:
        result = tool.execute({"operation": "list_directory", "path": ""})
        assert result.success is False

    def test_non_string_path_returns_failure(self, tool: FileTool) -> None:
        result = tool.execute({"operation": "list_directory", "path": 99})
        assert result.success is False

    def test_empty_pattern_returns_failure(
        self, tool: FileTool, tmp_path: Path
    ) -> None:
        result = tool.execute({
            "operation": "list_directory",
            "path": str(tmp_path),
            "pattern": "",
        })
        assert result.success is False
        assert "pattern" in result.error.lower()

    def test_non_bool_recursive_returns_failure(
        self, tool: FileTool, tmp_path: Path
    ) -> None:
        result = tool.execute({
            "operation": "list_directory",
            "path": str(tmp_path),
            "recursive": "yes",
        })
        assert result.success is False
        assert "recursive" in result.error.lower()

    def test_int_recursive_returns_failure(
        self, tool: FileTool, tmp_path: Path
    ) -> None:
        result = tool.execute({
            "operation": "list_directory",
            "path": str(tmp_path),
            "recursive": 1,
        })
        assert result.success is False

    def test_permission_error_returns_failure(
        self, tool: FileTool, tmp_path: Path
    ) -> None:
        with patch.object(Path, "glob", side_effect=PermissionError):
            result = tool.execute({
                "operation": "list_directory",
                "path": str(tmp_path),
            })
        assert result.success is False
        assert "permission" in result.error.lower()


# ══════════════════════════════════════════════════════════════════════════════
# list_directory — metadata
# ══════════════════════════════════════════════════════════════════════════════

class TestListDirectoryToolMeta:
    """Metadata keys populated by a successful list_directory call."""

    @pytest.fixture
    def result(self, tool: FileTool, tmp_path: Path) -> ToolResult:
        (tmp_path / "one.txt").write_text("1")
        (tmp_path / "two.txt").write_text("2")
        return tool.execute({
            "operation": "list_directory",
            "path": str(tmp_path),
            "pattern": "*.txt",
            "recursive": False,
        })

    def test_metadata_operation_is_list_directory(self, result: ToolResult) -> None:
        assert result.metadata["operation"] == "list_directory"

    def test_metadata_contains_path(self, result: ToolResult) -> None:
        assert "path" in result.metadata

    def test_metadata_contains_pattern(self, result: ToolResult) -> None:
        assert result.metadata["pattern"] == "*.txt"

    def test_metadata_contains_recursive(self, result: ToolResult) -> None:
        assert result.metadata["recursive"] is False

    def test_metadata_count_matches_output_length(self, result: ToolResult) -> None:
        assert result.metadata["count"] == len(result.output)

    def test_tool_name_stamped(self, tool: FileTool, tmp_path: Path) -> None:
        result = tool.execute({
            "operation": "list_directory",
            "path": str(tmp_path),
        })
        assert result.tool_name == "file_tool"


# ══════════════════════════════════════════════════════════════════════════════
# path_exists — happy path
# ══════════════════════════════════════════════════════════════════════════════

class TestPathExistsTool:
    """path_exists: existing file, existing dir, and non-existent path."""

    def test_existing_file_returns_true(self, tool: FileTool, tmp_path: Path) -> None:
        f = tmp_path / "real.txt"
        f.write_text("exists")
        result = tool.execute({"operation": "path_exists", "path": str(f)})
        assert result.success is True
        assert result.output is True

    def test_existing_directory_returns_true(
        self, tool: FileTool, tmp_path: Path
    ) -> None:
        result = tool.execute({"operation": "path_exists", "path": str(tmp_path)})
        assert result.success is True
        assert result.output is True

    def test_nonexistent_path_is_success_with_false_output(
        self, tool: FileTool, tmp_path: Path
    ) -> None:
        result = tool.execute({
            "operation": "path_exists",
            "path": str(tmp_path / "ghost"),
        })
        assert result.success is True
        assert result.output is False

    def test_nonexistent_path_success_is_true(
        self, tool: FileTool, tmp_path: Path
    ) -> None:
        """A non-existent path is not an error — it's a truthful False answer."""
        result = tool.execute({
            "operation": "path_exists",
            "path": str(tmp_path / "no_such_file.txt"),
        })
        assert result.success is True

    def test_output_is_bool(self, tool: FileTool, tmp_path: Path) -> None:
        f = tmp_path / "b.txt"
        f.write_text("x")
        result = tool.execute({"operation": "path_exists", "path": str(f)})
        assert isinstance(result.output, bool)

    def test_extra_keys_are_ignored(self, tool: FileTool, tmp_path: Path) -> None:
        result = tool.execute({
            "operation": "path_exists",
            "path": str(tmp_path),
            "bonus": "ignored",
        })
        assert result.success is True


# ══════════════════════════════════════════════════════════════════════════════
# path_exists — errors
# ══════════════════════════════════════════════════════════════════════════════

class TestPathExistsToolErrors:
    """Validation failures and OS errors for path_exists."""

    def test_missing_path_returns_failure(self, tool: FileTool) -> None:
        result = tool.execute({"operation": "path_exists"})
        assert result.success is False
        assert "path" in result.error.lower()

    def test_empty_path_returns_failure(self, tool: FileTool) -> None:
        result = tool.execute({"operation": "path_exists", "path": ""})
        assert result.success is False

    def test_whitespace_path_returns_failure(self, tool: FileTool) -> None:
        result = tool.execute({"operation": "path_exists", "path": "  "})
        assert result.success is False

    def test_non_string_path_returns_failure(self, tool: FileTool) -> None:
        result = tool.execute({"operation": "path_exists", "path": []})
        assert result.success is False

    def test_none_path_returns_failure(self, tool: FileTool) -> None:
        result = tool.execute({"operation": "path_exists", "path": None})
        assert result.success is False

    def test_permission_error_returns_failure(
        self, tool: FileTool, tmp_path: Path
    ) -> None:
        with patch.object(Path, "exists", side_effect=PermissionError):
            result = tool.execute({
                "operation": "path_exists",
                "path": str(tmp_path / "secret"),
            })
        assert result.success is False
        assert "permission" in result.error.lower()

    def test_os_error_returns_failure(self, tool: FileTool, tmp_path: Path) -> None:
        with patch.object(Path, "exists", side_effect=OSError("io error")):
            result = tool.execute({
                "operation": "path_exists",
                "path": str(tmp_path / "bad"),
            })
        assert result.success is False
        assert "io error" in result.error


# ══════════════════════════════════════════════════════════════════════════════
# path_exists — metadata
# ══════════════════════════════════════════════════════════════════════════════

class TestPathExistsToolMeta:
    """Metadata returned by a successful path_exists call."""

    def test_metadata_operation_is_path_exists(
        self, tool: FileTool, tmp_path: Path
    ) -> None:
        result = tool.execute({
            "operation": "path_exists",
            "path": str(tmp_path),
        })
        assert result.metadata["operation"] == "path_exists"

    def test_metadata_contains_path(self, tool: FileTool, tmp_path: Path) -> None:
        result = tool.execute({
            "operation": "path_exists",
            "path": str(tmp_path),
        })
        assert "path" in result.metadata

    def test_tool_name_stamped(self, tool: FileTool, tmp_path: Path) -> None:
        result = tool.execute({
            "operation": "path_exists",
            "path": str(tmp_path),
        })
        assert result.tool_name == "file_tool"

    def test_metadata_present_for_nonexistent_path(
        self, tool: FileTool, tmp_path: Path
    ) -> None:
        result = tool.execute({
            "operation": "path_exists",
            "path": str(tmp_path / "missing"),
        })
        assert result.success is True
        assert "path" in result.metadata


# ══════════════════════════════════════════════════════════════════════════════
# search_files — happy path
# ══════════════════════════════════════════════════════════════════════════════

class TestSearchFilesTool:
    """search_files: basic recursive search, non-recursive, file-only results."""

    @pytest.fixture
    def tree(self, tmp_path: Path) -> Path:
        """
        tmp_path/
          a.py
          b.txt
          sub/
            c.py
            d.txt
            deep/
              e.py
        """
        (tmp_path / "a.py").write_text("a")
        (tmp_path / "b.txt").write_text("b")
        sub = tmp_path / "sub"
        sub.mkdir()
        (sub / "c.py").write_text("c")
        (sub / "d.txt").write_text("d")
        deep = sub / "deep"
        deep.mkdir()
        (deep / "e.py").write_text("e")
        return tmp_path

    def test_recursive_search_finds_all_matching_files(
        self, tool: FileTool, tree: Path
    ) -> None:
        result = tool.execute({
            "operation": "search_files",
            "directory": str(tree),
            "pattern": "*.py",
        })
        assert result.success is True
        names = [Path(p).name for p in result.output]
        assert "a.py" in names
        assert "c.py" in names
        assert "e.py" in names

    def test_recursive_default_is_true(
        self, tool: FileTool, tree: Path
    ) -> None:
        result = tool.execute({
            "operation": "search_files",
            "directory": str(tree),
            "pattern": "*.py",
        })
        names = [Path(p).name for p in result.output]
        assert "e.py" in names  # inside sub/deep/

    def test_non_recursive_excludes_subdirectories(
        self, tool: FileTool, tree: Path
    ) -> None:
        result = tool.execute({
            "operation": "search_files",
            "directory": str(tree),
            "pattern": "*.py",
            "recursive": False,
        })
        names = [Path(p).name for p in result.output]
        assert "a.py" in names
        assert "c.py" not in names
        assert "e.py" not in names

    def test_output_contains_only_files(
        self, tool: FileTool, tree: Path
    ) -> None:
        """Directories must never appear in search_files results."""
        result = tool.execute({
            "operation": "search_files",
            "directory": str(tree),
            "pattern": "*",
        })
        for p in result.output:
            assert Path(p).is_file(), f"{p!r} is not a file"

    def test_output_is_sorted(self, tool: FileTool, tree: Path) -> None:
        result = tool.execute({
            "operation": "search_files",
            "directory": str(tree),
            "pattern": "*.py",
        })
        assert result.output == sorted(result.output)

    def test_output_contains_absolute_paths(
        self, tool: FileTool, tree: Path
    ) -> None:
        result = tool.execute({
            "operation": "search_files",
            "directory": str(tree),
            "pattern": "*.py",
        })
        for p in result.output:
            assert Path(p).is_absolute()

    def test_no_match_returns_empty_list(
        self, tool: FileTool, tree: Path
    ) -> None:
        result = tool.execute({
            "operation": "search_files",
            "directory": str(tree),
            "pattern": "*.rs",
        })
        assert result.success is True
        assert result.output == []

    def test_extra_keys_are_ignored(self, tool: FileTool, tree: Path) -> None:
        result = tool.execute({
            "operation": "search_files",
            "directory": str(tree),
            "pattern": "*.py",
            "surprise": "value",
        })
        assert result.success is True


# ══════════════════════════════════════════════════════════════════════════════
# search_files — glob pattern matching
# ══════════════════════════════════════════════════════════════════════════════

class TestSearchFilesToolGlob:
    """Pattern matching accuracy and files-only guarantee."""

    @pytest.fixture
    def mixed(self, tmp_path: Path) -> Path:
        (tmp_path / "data.csv").write_text("csv")
        (tmp_path / "report.md").write_text("md")
        (tmp_path / "script.py").write_text("py")
        (tmp_path / "other.py").write_text("py2")
        sub = tmp_path / "sub"
        sub.mkdir()
        (sub / "inner.csv").write_text("inner")
        return tmp_path

    def test_csv_pattern_matches_csv_only(
        self, tool: FileTool, mixed: Path
    ) -> None:
        result = tool.execute({
            "operation": "search_files",
            "directory": str(mixed),
            "pattern": "*.csv",
        })
        names = [Path(p).name for p in result.output]
        assert all(n.endswith(".csv") for n in names)
        assert "script.py" not in names

    def test_md_pattern_matches_md_only(
        self, tool: FileTool, mixed: Path
    ) -> None:
        result = tool.execute({
            "operation": "search_files",
            "directory": str(mixed),
            "pattern": "*.md",
        })
        names = [Path(p).name for p in result.output]
        assert names == ["report.md"]

    def test_directories_excluded_even_with_wildcard(
        self, tool: FileTool, mixed: Path
    ) -> None:
        result = tool.execute({
            "operation": "search_files",
            "directory": str(mixed),
            "pattern": "*",
            "recursive": False,
        })
        # "sub" is a directory — must not appear
        names = [Path(p).name for p in result.output]
        assert "sub" not in names

    def test_recursive_csv_includes_nested(
        self, tool: FileTool, mixed: Path
    ) -> None:
        result = tool.execute({
            "operation": "search_files",
            "directory": str(mixed),
            "pattern": "*.csv",
            "recursive": True,
        })
        names = [Path(p).name for p in result.output]
        assert "inner.csv" in names


# ══════════════════════════════════════════════════════════════════════════════
# search_files — errors
# ══════════════════════════════════════════════════════════════════════════════

class TestSearchFilesToolErrors:
    """Failures: missing dir, file-not-dir, missing/empty params."""

    def test_directory_not_found_returns_failure(
        self, tool: FileTool, tmp_path: Path
    ) -> None:
        result = tool.execute({
            "operation": "search_files",
            "directory": str(tmp_path / "no_such"),
            "pattern": "*.py",
        })
        assert result.success is False
        assert "not found" in result.error.lower()

    def test_directory_is_a_file_returns_failure(
        self, tool: FileTool, tmp_path: Path
    ) -> None:
        f = tmp_path / "afile.txt"
        f.write_text("x")
        result = tool.execute({
            "operation": "search_files",
            "directory": str(f),
            "pattern": "*.py",
        })
        assert result.success is False
        assert "not a directory" in result.error.lower()

    def test_missing_directory_key_returns_failure(self, tool: FileTool) -> None:
        result = tool.execute({"operation": "search_files", "pattern": "*.py"})
        assert result.success is False
        assert "directory" in result.error.lower()

    def test_empty_directory_returns_failure(self, tool: FileTool) -> None:
        result = tool.execute({
            "operation": "search_files",
            "directory": "",
            "pattern": "*.py",
        })
        assert result.success is False

    def test_non_string_directory_returns_failure(self, tool: FileTool) -> None:
        result = tool.execute({
            "operation": "search_files",
            "directory": 42,
            "pattern": "*.py",
        })
        assert result.success is False

    def test_missing_pattern_key_returns_failure(
        self, tool: FileTool, tmp_path: Path
    ) -> None:
        result = tool.execute({
            "operation": "search_files",
            "directory": str(tmp_path),
        })
        assert result.success is False
        assert "pattern" in result.error.lower()

    def test_empty_pattern_returns_failure(
        self, tool: FileTool, tmp_path: Path
    ) -> None:
        result = tool.execute({
            "operation": "search_files",
            "directory": str(tmp_path),
            "pattern": "",
        })
        assert result.success is False
        assert "pattern" in result.error.lower()

    def test_whitespace_pattern_returns_failure(
        self, tool: FileTool, tmp_path: Path
    ) -> None:
        result = tool.execute({
            "operation": "search_files",
            "directory": str(tmp_path),
            "pattern": "   ",
        })
        assert result.success is False

    def test_non_bool_recursive_returns_failure(
        self, tool: FileTool, tmp_path: Path
    ) -> None:
        result = tool.execute({
            "operation": "search_files",
            "directory": str(tmp_path),
            "pattern": "*.py",
            "recursive": "true",
        })
        assert result.success is False
        assert "recursive" in result.error.lower()

    def test_permission_error_returns_failure(
        self, tool: FileTool, tmp_path: Path
    ) -> None:
        with patch.object(Path, "rglob", side_effect=PermissionError):
            result = tool.execute({
                "operation": "search_files",
                "directory": str(tmp_path),
                "pattern": "*.py",
            })
        assert result.success is False
        assert "permission" in result.error.lower()

    def test_os_error_returns_failure(self, tool: FileTool, tmp_path: Path) -> None:
        with patch.object(Path, "rglob", side_effect=OSError("disk read error")):
            result = tool.execute({
                "operation": "search_files",
                "directory": str(tmp_path),
                "pattern": "*.py",
            })
        assert result.success is False
        assert "disk read error" in result.error


# ══════════════════════════════════════════════════════════════════════════════
# search_files — metadata
# ══════════════════════════════════════════════════════════════════════════════

class TestSearchFilesToolMeta:
    """Metadata keys populated by a successful search_files call."""

    @pytest.fixture
    def result(self, tool: FileTool, tmp_path: Path) -> ToolResult:
        (tmp_path / "x.py").write_text("x")
        (tmp_path / "y.py").write_text("y")
        return tool.execute({
            "operation": "search_files",
            "directory": str(tmp_path),
            "pattern": "*.py",
            "recursive": True,
        })

    def test_metadata_operation_is_search_files(self, result: ToolResult) -> None:
        assert result.metadata["operation"] == "search_files"

    def test_metadata_contains_directory(self, result: ToolResult) -> None:
        assert "directory" in result.metadata

    def test_metadata_contains_pattern(self, result: ToolResult) -> None:
        assert result.metadata["pattern"] == "*.py"

    def test_metadata_contains_recursive(self, result: ToolResult) -> None:
        assert result.metadata["recursive"] is True

    def test_metadata_count_matches_output_length(self, result: ToolResult) -> None:
        assert result.metadata["count"] == len(result.output)

    def test_tool_name_stamped(self, tool: FileTool, tmp_path: Path) -> None:
        (tmp_path / "z.py").write_text("z")
        result = tool.execute({
            "operation": "search_files",
            "directory": str(tmp_path),
            "pattern": "*.py",
        })
        assert result.tool_name == "file_tool"

    def test_metadata_on_failure_contains_operation(
        self, tool: FileTool, tmp_path: Path
    ) -> None:
        result = tool.execute({
            "operation": "search_files",
            "directory": str(tmp_path / "ghost"),
            "pattern": "*.py",
        })
        assert result.success is False
        assert result.metadata.get("operation") == "search_files"


# ══════════════════════════════════════════════════════════════════════════════
# ToolRegistry integration
# ══════════════════════════════════════════════════════════════════════════════

class TestFileToolRegistration:
    """FileTool plugs into ToolRegistry without any special casing."""

    def test_registers_under_file_tool_name(self) -> None:
        registry = ToolRegistry()
        registry.register(FileTool())
        assert registry.is_registered("file_tool")

    def test_read_file_executes_through_registry(self, tmp_path: Path) -> None:
        registry = ToolRegistry()
        registry.register(FileTool())
        f = tmp_path / "reg.txt"
        f.write_text("via registry", encoding="utf-8")
        result = registry.execute("file_tool", {
            "operation": "read_file",
            "path": str(f),
        })
        assert result.success is True
        assert result.output == "via registry"

    def test_list_directory_executes_through_registry(self, tmp_path: Path) -> None:
        registry = ToolRegistry()
        registry.register(FileTool())
        (tmp_path / "entry.txt").write_text("e")
        result = registry.execute("file_tool", {
            "operation": "list_directory",
            "path": str(tmp_path),
        })
        assert result.success is True
        assert any("entry.txt" in p for p in result.output)

    def test_path_exists_executes_through_registry(self, tmp_path: Path) -> None:
        registry = ToolRegistry()
        registry.register(FileTool())
        result = registry.execute("file_tool", {
            "operation": "path_exists",
            "path": str(tmp_path),
        })
        assert result.success is True
        assert result.output is True

    def test_search_files_executes_through_registry(self, tmp_path: Path) -> None:
        registry = ToolRegistry()
        registry.register(FileTool())
        (tmp_path / "search_me.py").write_text("s")
        result = registry.execute("file_tool", {
            "operation": "search_files",
            "directory": str(tmp_path),
            "pattern": "*.py",
        })
        assert result.success is True
        assert any("search_me.py" in p for p in result.output)

    def test_registry_stamps_tool_name(self, tmp_path: Path) -> None:
        registry = ToolRegistry()
        registry.register(FileTool())
        f = tmp_path / "stamp.txt"
        f.write_text("s", encoding="utf-8")
        result = registry.execute("file_tool", {
            "operation": "read_file",
            "path": str(f),
        })
        assert result.tool_name == "file_tool"

    def test_failure_through_registry_has_tool_name(self, tmp_path: Path) -> None:
        registry = ToolRegistry()
        registry.register(FileTool())
        result = registry.execute("file_tool", {
            "operation": "read_file",
            "path": str(tmp_path / "ghost.txt"),
        })
        assert result.success is False
        assert result.tool_name == "file_tool"

    def test_cannot_register_twice(self) -> None:
        from paios.tools.registry import DuplicateToolError
        registry = ToolRegistry()
        registry.register(FileTool())
        with pytest.raises(DuplicateToolError):
            registry.register(FileTool())

    def test_appears_in_list_tools(self) -> None:
        registry = ToolRegistry()
        registry.register(FileTool())
        names = [t["name"] for t in registry.list_tools()]
        assert "file_tool" in names
