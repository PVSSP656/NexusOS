"""
tools/clipboard.py — ClipboardTool: system clipboard read/write.

Single responsibility:
    Provide agents with controlled, audited access to the system clipboard.
    Two operations are supported: reading the current clipboard contents and
    writing new text to the clipboard. Both return structured ToolResult
    values and never raise for expected failures.

Operation dispatch:
    ClipboardTool is a two-operation tool. The caller selects an operation
    via the ``operation`` parameter. Unknown parameters are silently ignored
    per the ToolPort contract.

Supported operations:

    read
        Return the current clipboard contents as a string.
        The clipboard may legally be empty — an empty string is a
        success, not a failure.  If the clipboard contains non-text
        data (e.g. an image) the behaviour depends on the platform
        backend: pyperclip returns an empty string in most cases.
        Parameters:
            (none beyond ``operation``)
        Output: str — clipboard text (may be empty string).
        Metadata keys: operation, length (int), is_empty (bool).

    write
        Replace the clipboard contents with the provided text.
        Parameters:
            text (str, required) — The string to place on the clipboard.
                                   Empty strings are accepted (clearing
                                   the clipboard is a legitimate action).
        Output: str — confirmation message including the character count.
        Metadata keys: operation, length (int).

Backend:
    All clipboard I/O goes through ``pyperclip`` (version >= 1.8), which
    selects the correct native mechanism per platform:

        Windows  -> win32clipboard / ctypes
        macOS    -> pbcopy / pbpaste
        Linux    -> xclip, xsel, wl-clipboard, or Qt

    On platforms or environments where no clipboard mechanism is available
    (headless CI, WSL without a display server) ``pyperclip`` raises
    ``PyperclipException``.  ClipboardTool catches this and returns a
    descriptive ToolResult(success=False) so the caller can degrade
    gracefully instead of crashing.

    The ``_backend`` seam (a pair of callables injected at construction
    time) exists purely for unit-test isolation.  Production code always
    passes ``None`` (the default), which resolves to the real pyperclip
    functions.  Tests inject lightweight fakes so that no display server
    or native clipboard is required during ``pytest``.

Safety notes:
    - ClipboardTool does NOT gate writes behind a user-confirmation prompt.
      The content being written is visible to the caller and is always a
      plain string — there is no shell execution, no file mutation, and
      no destructive action.  The SRS confirmation gate applies to
      operations that destroy or move data; writing text to the clipboard
      is reversible and low-risk.
    - Every read and write is logged at DEBUG level with length metadata.
      Clipboard text itself is NOT logged (it may contain passwords, API
      keys, or personal data).  Only the character count is recorded.
    - Maximum write length: 1 MiB (1_048_576 characters).  This prevents
      agents from accidentally placing enormous strings on the clipboard,
      which can crash some clipboard managers.

Parameters summary:
    operation  "read" | "write"
    text       str -- text to write (write operation only, required)

Registry key:  "clipboard"
Output types:  str (read, write)
"""

from __future__ import annotations

from typing import Any, Callable

import pyperclip

from paios.core.ports.tool import ToolResult
from paios.observability.logger import get_logger
from paios.tools.base import BaseTool

log = get_logger(__name__)

# ── Constants ─────────────────────────────────────────────────────────────────

_MAX_WRITE_LENGTH: int = 1_048_576  # 1 MiB character cap

_SUPPORTED_OPERATIONS: frozenset[str] = frozenset({"read", "write"})


# ── Type aliases for the backend callables ────────────────────────────────────

_CopyFn = Callable[[str], None]
_PasteFn = Callable[[], str]


# ── Tool implementation ───────────────────────────────────────────────────────

class ClipboardTool(BaseTool):
    """
    Read/write access to the system clipboard dispatched by ``operation``.

    Uses ``pyperclip`` as the cross-platform clipboard backend.  A pair of
    injectable callable seams (``copy_fn`` / ``paste_fn``) allow unit
    tests to replace the real pyperclip functions with fakes that do not
    require a display server or native clipboard.

    Registry key:  ``"clipboard"``
    Dispatch key:  ``"operation"``

    Example::

        tool = ClipboardTool()

        # Write to clipboard
        result = tool.execute({"operation": "write", "text": "hello"})
        assert result.success is True       # "Written 5 characters to clipboard."

        # Read from clipboard
        result = tool.execute({"operation": "read"})
        assert result.success is True
        assert result.output == "hello"

    For testing without a display server::

        fake_store: list[str] = [""]

        tool = ClipboardTool(
            copy_fn=lambda t: fake_store.__setitem__(0, t),
            paste_fn=lambda: fake_store[0],
        )
    """

    def __init__(
        self,
        copy_fn: _CopyFn | None = None,
        paste_fn: _PasteFn | None = None,
    ) -> None:
        """
        Args:
            copy_fn:  Callable that writes a string to the clipboard.
                      Defaults to ``pyperclip.copy``.  Inject a fake in tests.
            paste_fn: Callable that returns the current clipboard string.
                      Defaults to ``pyperclip.paste``.  Inject a fake in tests.
        """
        self._copy_fn: _CopyFn = copy_fn if copy_fn is not None else pyperclip.copy
        self._paste_fn: _PasteFn = paste_fn if paste_fn is not None else pyperclip.paste

    # ── ToolPort properties ───────────────────────────────────────────────

    @property
    def name(self) -> str:
        return "clipboard"

    @property
    def description(self) -> str:
        return (
            "Read the current system clipboard contents or write new text to "
            "the clipboard. Select the operation via the 'operation' parameter "
            "('read' to retrieve, 'write' to replace)."
        )

    # ── BaseTool implementation ───────────────────────────────────────────

    def _run(self, parameters: dict[str, Any]) -> ToolResult:
        """
        Dispatch to the requested clipboard operation.

        Args:
            parameters: Must contain an ``operation`` key whose value is
                        ``"read"`` or ``"write"``.  The ``"write"`` operation
                        also requires a ``"text"`` key.  Unknown keys are
                        silently ignored.

        Returns:
            ToolResult -- always.  ``success=False`` for unknown or missing
            operations, bad parameter types, over-length text, and backend
            failures (clipboard unavailable on headless systems).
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

        if operation == "read":
            return self._read()
        # operation == "write" — the only remaining branch
        return self._write(parameters)

    # ── Operation handlers ────────────────────────────────────────────────

    def _read(self) -> ToolResult:
        """
        Return the current clipboard contents as a string.

        An empty clipboard is not an error — it returns
        ``ToolResult(success=True, output="")``.

        Returns:
            ToolResult(success=True, output=str) on success.
            ToolResult(success=False, error=...) if the clipboard backend
            is unavailable (e.g. no display server on headless Linux).
        """
        try:
            text: str = self._paste_fn()
        except pyperclip.PyperclipException as exc:
            return ToolResult(
                success=False,
                error=(
                    f"Clipboard is not available on this system: {exc}. "
                    "On Linux, install xclip or xsel. "
                    "On WSL, ensure a display server is running."
                ),
                metadata={"operation": "read"},
            )

        # Defensive: pyperclip.paste() always returns str, but guard anyway.
        if not isinstance(text, str):
            text = str(text)

        length = len(text)
        is_empty = length == 0

        log.debug(
            "clipboard_read",
            length=length,
            is_empty=is_empty,
        )

        return ToolResult(
            success=True,
            output=text,
            metadata={
                "operation": "read",
                "length": length,
                "is_empty": is_empty,
            },
        )

    def _write(self, parameters: dict[str, Any]) -> ToolResult:
        """
        Write text to the clipboard, replacing its current contents.

        Args:
            parameters: Must contain a ``"text"`` key with a string value.

        Returns:
            ToolResult(success=True, output=str) -- confirmation message.
            ToolResult(success=False, error=...) on validation error or
            if the clipboard backend is unavailable.
        """
        # ── Validate text parameter ────────────────────────────────────────

        _MISSING = object()
        raw_text = parameters.get("text", _MISSING)

        if raw_text is _MISSING:
            return ToolResult(
                success=False,
                error="Missing required parameter 'text' for operation 'write'.",
                metadata={"operation": "write"},
            )

        if not isinstance(raw_text, str):
            return ToolResult(
                success=False,
                error=(
                    f"'text' must be a string, got {type(raw_text).__name__!r}."
                ),
                metadata={"operation": "write"},
            )

        text: str = raw_text  # type narrowed to str

        if len(text) > _MAX_WRITE_LENGTH:
            return ToolResult(
                success=False,
                error=(
                    f"'text' is too long ({len(text):,} characters). "
                    f"Maximum allowed is {_MAX_WRITE_LENGTH:,} characters (1 MiB)."
                ),
                metadata={"operation": "write", "length": len(text)},
            )

        # ── Write to clipboard ─────────────────────────────────────────────

        try:
            self._copy_fn(text)
        except pyperclip.PyperclipException as exc:
            return ToolResult(
                success=False,
                error=(
                    f"Clipboard is not available on this system: {exc}. "
                    "On Linux, install xclip or xsel. "
                    "On WSL, ensure a display server is running."
                ),
                metadata={"operation": "write"},
            )

        length = len(text)

        log.debug(
            "clipboard_written",
            length=length,
        )

        return ToolResult(
            success=True,
            output=f"Written {length:,} character{'' if length == 1 else 's'} to clipboard.",
            metadata={
                "operation": "write",
                "length": length,
            },
        )
