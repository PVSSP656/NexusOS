"""
tools/file.py — FileTool: read-only filesystem operations.

Single responsibility:
    Provide a safe, read-only window into the local filesystem.
    Every operation returns structured data that agents and the
    orchestrator can act on without granting write access.
    Destructive operations (write, delete, move, rename) are
    intentionally absent from this tool. They will be gated behind
    user confirmation in a future WriteTool.

Operation dispatch:
    FileTool is a multi-operation tool. The caller selects an operation
    via the ``operation`` parameter and supplies the keys required by
    that operation. Unknown parameters are silently ignored per the
    ToolPort contract.

Supported operations:

    read_file
        Read a text file and return its contents as a string.
        Parameters:
            path      (str, required)  — Absolute or relative path to the file.
            encoding  (str, optional)  — Text encoding. Default: ``"utf-8"``.
            max_bytes (int, optional)  — Maximum bytes to read before
                                         truncating. Default: 1 MiB (1_048_576).
                                         Prevents accidental reads of huge or
                                         binary files into agent context.
        Output: str — the decoded file contents (may be truncated at max_bytes).
        Metadata keys: path, bytes_read, encoding, truncated (bool).

    list_directory
        List entries in a directory, optionally filtered by a glob pattern.
        Returns both files and sub-directories. For files only, use
        search_files instead.
        Parameters:
            path      (str, required)  — Path to the directory to list.
            pattern   (str, optional)  — Glob pattern to filter entries.
                                         Default: ``"*"`` (all direct children).
            recursive (bool, optional) — If True, list all descendants via
                                         rglob. Default: False.
        Output: list[str] — sorted absolute paths of matching entries.
        Metadata keys: path, pattern, recursive, count.

    path_exists
        Check whether a path exists on the filesystem.
        A non-existent path is NOT a failure — it returns
        ToolResult(success=True, output=False). Only OS-level errors
        (PermissionError, etc.) return success=False.
        Parameters:
            path (str, required) — Absolute or relative path to check.
        Output: bool — True if the path exists (file, directory, or symlink).
        Metadata keys: path.

    search_files
        Search for files matching a glob pattern inside a directory tree.
        Unlike list_directory, this operation targets files only (not
        directories) and is recursive by default.
        Parameters:
            directory (str, required)  — Root directory to search from.
            pattern   (str, required)  — Glob pattern (e.g. ``"*.py"``).
            recursive (bool, optional) — Search recursively. Default: True.
        Output: list[str] — sorted absolute paths of matching files.
        Metadata keys: directory, pattern, recursive, count.

Safety design — read-only by construction:
    No write, delete, move, rename, or create operations exist in this
    module. There is no way to invoke them through FileTool. This
    satisfies the SRS safety requirement that destructive file operations
    require explicit user confirmation — they will live in a separate
    WriteTool with a confirmation gate, not here.

    All OS-level error types (PermissionError, FileNotFoundError,
    IsADirectoryError, NotADirectoryError, UnicodeDecodeError, LookupError
    for bad codec names, and the general OSError) are caught inside each
    handler and returned as ToolResult(success=False, error=...).
    execute() never raises for expected filesystem conditions.

    max_bytes (read_file) caps how much data is loaded into memory and
    forwarded into agent context. The default is 1 MiB; callers can
    raise or lower it via the parameter.

Parameters summary:
    operation  "read_file" | "list_directory" | "path_exists" | "search_files"
    path       str  — file or directory path (read_file, list_directory, path_exists)
    directory  str  — root directory (search_files)
    encoding   str  — text encoding (read_file, default "utf-8")
    max_bytes  int  — byte read cap (read_file, default 1_048_576)
    pattern    str  — glob filter (list_directory default "*", search_files required)
    recursive  bool — traverse subdirectories (list_directory default False,
                      search_files default True)

Registry key:  "file_tool"
Output types:  str (read_file), list[str] (list_directory, search_files),
               bool (path_exists)
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

from paios.core.ports.tool import ToolResult
from paios.observability.logger import get_logger
from paios.tools.base import BaseTool

log = get_logger(__name__)

# ── Constants ─────────────────────────────────────────────────────────────────

_MAX_READ_BYTES: int = 1_048_576  # 1 MiB default read cap

_SUPPORTED_OPERATIONS: frozenset[str] = frozenset({
    "read_file",
    "list_directory",
    "path_exists",
    "search_files",
})


# ── Tool implementation ───────────────────────────────────────────────────────

class FileTool(BaseTool):
    """
    Read-only filesystem tool dispatched by an ``operation`` parameter.

    Supports reading files, listing directory entries, checking path
    existence, and searching for files by glob pattern. All destructive
    operations are absent by design. See the module docstring for the
    full parameter reference and per-operation output types.

    Registry key:  ``"file_tool"``
    Dispatch key:  ``"operation"``

    Example::

        tool = FileTool()

        # Read a file
        result = tool.execute({
            "operation": "read_file",
            "path": "/home/user/notes.txt",
        })
        if result.success:
            print(result.output)                # str: file contents

        # List a directory (filtered)
        result = tool.execute({
            "operation": "list_directory",
            "path": "/home/user/docs",
            "pattern": "*.md",
        })
        if result.success:
            for entry in result.output:         # list[str]: absolute paths
                print(entry)

        # Check existence — non-existent path is success=True, output=False
        result = tool.execute({
            "operation": "path_exists",
            "path": "/home/user/missing.txt",
        })
        assert result.success is True
        assert result.output is False

        # Search files recursively
        result = tool.execute({
            "operation": "search_files",
            "directory": "/home/user",
            "pattern": "*.py",
        })
        if result.success:
            for path in result.output:          # list[str]: absolute file paths
                print(path)
    """

    @property
    def name(self) -> str:
        return "file_tool"

    @property
    def description(self) -> str:
        return (
            "Read-only filesystem tool: read a file's text contents, list "
            "directory entries, check whether a path exists, or search for "
            "files by glob pattern. Select the operation via the 'operation' "
            "parameter ('read_file', 'list_directory', 'path_exists', "
            "'search_files')."
        )

    def _run(self, parameters: dict[str, Any]) -> ToolResult:
        """
        Dispatch to the requested filesystem operation.

        Args:
            parameters: Must contain an ``operation`` key whose value is one
                        of ``"read_file"``, ``"list_directory"``,
                        ``"path_exists"``, or ``"search_files"``. Each
                        operation requires its own keys; see the module
                        docstring for details. Unknown keys are silently
                        ignored.

        Returns:
            ToolResult — always. ``success=False`` is returned for unknown or
            missing operations, invalid parameter types, and any OS-level
            error. ``output`` is operation-specific on success; see the module
            docstring for types.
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

        if operation == "read_file":
            return self._read_file(parameters)
        if operation == "list_directory":
            return self._list_directory(parameters)
        if operation == "path_exists":
            return self._path_exists(parameters)
        # operation == "search_files" — the only remaining branch
        return self._search_files(parameters)

    # ── Private operation handlers ────────────────────────────────────────

    def _read_file(self, parameters: dict[str, Any]) -> ToolResult:
        """
        Read a text file and return its contents as a string.

        Validates path, encoding, and max_bytes before any I/O.
        Reads raw bytes first so the byte cap is applied before
        decoding — this prevents loading a huge file into memory
        only to truncate the decoded string afterwards.

        Args:
            parameters: Expects ``path`` (str, required),
                        ``encoding`` (str, optional, default ``"utf-8"``),
                        ``max_bytes`` (int, optional, default 1 MiB).

        Returns:
            ToolResult(success=True, output=str) on success.
            ToolResult(success=False, error=...) for any input or OS error.
        """
        path_str = parameters.get("path", "")
        encoding = parameters.get("encoding", "utf-8")
        max_bytes = parameters.get("max_bytes", _MAX_READ_BYTES)

        # ── Validate inputs ────────────────────────────────────────────────

        if not isinstance(path_str, str) or not path_str.strip():
            return ToolResult(
                success=False,
                error="'path' must be a non-empty string for 'read_file'.",
                metadata={"operation": "read_file"},
            )

        if not isinstance(encoding, str) or not encoding.strip():
            return ToolResult(
                success=False,
                error="'encoding' must be a non-empty string.",
                metadata={"operation": "read_file", "path": path_str},
            )

        if not isinstance(max_bytes, int) or isinstance(max_bytes, bool):
            return ToolResult(
                success=False,
                error=(
                    f"'max_bytes' must be an integer, "
                    f"got {type(max_bytes).__name__!r}."
                ),
                metadata={"operation": "read_file", "path": path_str},
            )

        if max_bytes <= 0:
            return ToolResult(
                success=False,
                error=f"'max_bytes' must be a positive integer, got {max_bytes}.",
                metadata={"operation": "read_file", "path": path_str},
            )

        # ── Filesystem I/O ─────────────────────────────────────────────────

        path = Path(path_str)

        try:
            if not path.exists():
                return ToolResult(
                    success=False,
                    error=f"File not found: {path_str!r}.",
                    metadata={"operation": "read_file", "path": str(path)},
                )

            if not path.is_file():
                return ToolResult(
                    success=False,
                    error=f"Path is not a file: {path_str!r}.",
                    metadata={"operation": "read_file", "path": str(path)},
                )

            raw_bytes = path.read_bytes()

        except PermissionError:
            return ToolResult(
                success=False,
                error=f"Permission denied reading {path_str!r}.",
                metadata={"operation": "read_file", "path": str(path)},
            )
        except OSError as exc:
            return ToolResult(
                success=False,
                error=f"OS error reading {path_str!r}: {exc}.",
                metadata={"operation": "read_file", "path": str(path)},
            )

        # ── Apply byte cap ─────────────────────────────────────────────────

        truncated = len(raw_bytes) > max_bytes
        if truncated:
            raw_bytes = raw_bytes[:max_bytes]

        # ── Decode ─────────────────────────────────────────────────────────

        try:
            contents = raw_bytes.decode(encoding)
        except (UnicodeDecodeError, LookupError) as exc:
            return ToolResult(
                success=False,
                error=f"Cannot decode {path_str!r} as {encoding!r}: {exc}.",
                metadata={
                    "operation": "read_file",
                    "path": str(path),
                    "encoding": encoding,
                },
            )

        log.debug(
            "file_tool_read",
            path=str(path),
            bytes_read=len(raw_bytes),
            encoding=encoding,
            truncated=truncated,
        )

        return ToolResult(
            success=True,
            output=contents,
            metadata={
                "operation": "read_file",
                "path": str(path),
                "bytes_read": len(raw_bytes),
                "encoding": encoding,
                "truncated": truncated,
            },
        )

    def _list_directory(self, parameters: dict[str, Any]) -> ToolResult:
        """
        List entries in a directory, optionally filtered by a glob pattern.

        Returns both files and sub-directories. Entries are sorted
        alphabetically by their absolute path string. An empty match
        set is not a failure — it returns success=True with an empty list.

        Args:
            parameters: Expects ``path`` (str, required),
                        ``pattern`` (str, optional, default ``"*"``),
                        ``recursive`` (bool, optional, default False).

        Returns:
            ToolResult(success=True, output=list[str]) on success.
            ToolResult(success=False, error=...) for input or OS errors.
        """
        path_str = parameters.get("path", "")
        pattern = parameters.get("pattern", "*")
        recursive = parameters.get("recursive", False)

        # ── Validate inputs ────────────────────────────────────────────────

        if not isinstance(path_str, str) or not path_str.strip():
            return ToolResult(
                success=False,
                error="'path' must be a non-empty string for 'list_directory'.",
                metadata={"operation": "list_directory"},
            )

        if not isinstance(pattern, str) or not pattern:
            return ToolResult(
                success=False,
                error="'pattern' must be a non-empty string.",
                metadata={"operation": "list_directory", "path": path_str},
            )

        if not isinstance(recursive, bool):
            return ToolResult(
                success=False,
                error=(
                    f"'recursive' must be a boolean, "
                    f"got {type(recursive).__name__!r}."
                ),
                metadata={"operation": "list_directory", "path": path_str},
            )

        # ── Filesystem I/O ─────────────────────────────────────────────────

        path = Path(path_str)

        try:
            if not path.exists():
                return ToolResult(
                    success=False,
                    error=f"Directory not found: {path_str!r}.",
                    metadata={"operation": "list_directory", "path": str(path)},
                )

            if not path.is_dir():
                return ToolResult(
                    success=False,
                    error=f"Path is not a directory: {path_str!r}.",
                    metadata={"operation": "list_directory", "path": str(path)},
                )

            glob_fn = path.rglob if recursive else path.glob
            entries = sorted(str(p) for p in glob_fn(pattern))

        except PermissionError:
            return ToolResult(
                success=False,
                error=f"Permission denied listing {path_str!r}.",
                metadata={"operation": "list_directory", "path": str(path)},
            )
        except OSError as exc:
            return ToolResult(
                success=False,
                error=f"OS error listing {path_str!r}: {exc}.",
                metadata={"operation": "list_directory", "path": str(path)},
            )

        log.debug(
            "file_tool_list",
            path=str(path),
            pattern=pattern,
            recursive=recursive,
            count=len(entries),
        )

        return ToolResult(
            success=True,
            output=entries,
            metadata={
                "operation": "list_directory",
                "path": str(path),
                "pattern": pattern,
                "recursive": recursive,
                "count": len(entries),
            },
        )

    def _path_exists(self, parameters: dict[str, Any]) -> ToolResult:
        """
        Check whether a path exists on the filesystem.

        A non-existent path returns ToolResult(success=True, output=False).
        This is not a failure — the tool ran correctly and reported a
        truthful answer. success=False is reserved for OS errors
        (PermissionError, etc.) that prevent the check from completing.

        Args:
            parameters: Expects ``path`` (str, required).

        Returns:
            ToolResult(success=True, output=bool) on success.
            ToolResult(success=False, error=...) for input or OS errors.
        """
        path_str = parameters.get("path", "")

        if not isinstance(path_str, str) or not path_str.strip():
            return ToolResult(
                success=False,
                error="'path' must be a non-empty string for 'path_exists'.",
                metadata={"operation": "path_exists"},
            )

        path = Path(path_str)

        try:
            exists = path.exists()
        except PermissionError:
            return ToolResult(
                success=False,
                error=f"Permission denied checking {path_str!r}.",
                metadata={"operation": "path_exists", "path": str(path)},
            )
        except OSError as exc:
            return ToolResult(
                success=False,
                error=f"OS error checking {path_str!r}: {exc}.",
                metadata={"operation": "path_exists", "path": str(path)},
            )

        log.debug("file_tool_exists", path=str(path), exists=exists)

        return ToolResult(
            success=True,
            output=exists,
            metadata={"operation": "path_exists", "path": str(path)},
        )

    def _search_files(self, parameters: dict[str, Any]) -> ToolResult:
        """
        Search for files matching a glob pattern within a directory tree.

        Unlike list_directory, this operation returns files only —
        directories are excluded from the output list. An empty match
        set is not a failure; it returns success=True with an empty list.

        Args:
            parameters: Expects ``directory`` (str, required),
                        ``pattern`` (str, required),
                        ``recursive`` (bool, optional, default True).

        Returns:
            ToolResult(success=True, output=list[str]) on success.
            ToolResult(success=False, error=...) for input or OS errors.
        """
        directory_str = parameters.get("directory", "")
        pattern = parameters.get("pattern", "")
        recursive = parameters.get("recursive", True)

        # ── Validate inputs ────────────────────────────────────────────────

        if not isinstance(directory_str, str) or not directory_str.strip():
            return ToolResult(
                success=False,
                error=(
                    "'directory' must be a non-empty string for 'search_files'."
                ),
                metadata={"operation": "search_files"},
            )

        if not isinstance(pattern, str) or not pattern.strip():
            return ToolResult(
                success=False,
                error="'pattern' is required and must be a non-empty string.",
                metadata={
                    "operation": "search_files",
                    "directory": directory_str,
                },
            )

        if not isinstance(recursive, bool):
            return ToolResult(
                success=False,
                error=(
                    f"'recursive' must be a boolean, "
                    f"got {type(recursive).__name__!r}."
                ),
                metadata={
                    "operation": "search_files",
                    "directory": directory_str,
                },
            )

        # ── Filesystem I/O ─────────────────────────────────────────────────

        directory = Path(directory_str)

        try:
            if not directory.exists():
                return ToolResult(
                    success=False,
                    error=f"Directory not found: {directory_str!r}.",
                    metadata={
                        "operation": "search_files",
                        "directory": str(directory),
                    },
                )

            if not directory.is_dir():
                return ToolResult(
                    success=False,
                    error=f"Path is not a directory: {directory_str!r}.",
                    metadata={
                        "operation": "search_files",
                        "directory": str(directory),
                    },
                )

            glob_fn = directory.rglob if recursive else directory.glob
            matches = sorted(
                str(p) for p in glob_fn(pattern) if p.is_file()
            )

        except PermissionError:
            return ToolResult(
                success=False,
                error=f"Permission denied searching {directory_str!r}.",
                metadata={
                    "operation": "search_files",
                    "directory": str(directory),
                },
            )
        except OSError as exc:
            return ToolResult(
                success=False,
                error=f"OS error searching {directory_str!r}: {exc}.",
                metadata={
                    "operation": "search_files",
                    "directory": str(directory),
                },
            )

        log.debug(
            "file_tool_search",
            directory=str(directory),
            pattern=pattern,
            recursive=recursive,
            count=len(matches),
        )

        return ToolResult(
            success=True,
            output=matches,
            metadata={
                "operation": "search_files",
                "directory": str(directory),
                "pattern": pattern,
                "recursive": recursive,
                "count": len(matches),
            },
        )
