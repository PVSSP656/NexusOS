"""
tests/unit/test_clipboard_tool.py

Comprehensive unit tests for Phase 3 ClipboardTool:
    - tools/clipboard.py  (ClipboardTool — read, write)

All clipboard I/O is isolated via injectable copy_fn / paste_fn callables.
No display server, no native clipboard, no LLM, no network required.

Test structure:
    TestClipboardToolIdentity       — name, description, is-a-tool checks
    TestClipboardToolDispatch       — operation routing: missing / blank / unknown ops
    TestClipboardToolRead           — read happy path, empty clipboard, metadata
    TestClipboardToolReadBackend    — backend (PyperclipException) failures for read
    TestClipboardToolWrite          — write happy path, empty text, overwrite, metadata
    TestClipboardToolWriteValidation — parameter type and boundary validation for write
    TestClipboardToolWriteBackend   — backend (PyperclipException) failures for write
    TestClipboardToolMaxWriteLength — maximum write length enforcement (1 MiB boundary)
    TestClipboardToolLogging        — debug logging is called; clipboard text is NOT logged
    TestClipboardToolIsolation      — two instances with separate backends do not share state
    TestClipboardToolRegistration   — integrates correctly with ToolRegistry
"""

from __future__ import annotations

from typing import Any
from unittest.mock import MagicMock, call, patch

import pyperclip
import pytest

from paios.core.ports.tool import ToolResult
from paios.tools.base import BaseTool
from paios.tools.clipboard import ClipboardTool, _MAX_WRITE_LENGTH, _SUPPORTED_OPERATIONS
from paios.tools.registry import DuplicateToolError, ToolRegistry


# ══════════════════════════════════════════════════════════════════════════════
# Helpers / shared fixtures
# ══════════════════════════════════════════════════════════════════════════════

def _make_fake_backend(initial: str = "") -> tuple[list[str], ClipboardTool]:
    """
    Return (store, tool) where store is a one-element list acting as the
    clipboard backing store, and tool is a ClipboardTool that reads/writes it.
    """
    store: list[str] = [initial]
    tool = ClipboardTool(
        copy_fn=lambda text: store.__setitem__(0, text),
        paste_fn=lambda: store[0],
    )
    return store, tool


@pytest.fixture
def tool() -> ClipboardTool:
    """Fresh ClipboardTool backed by an empty in-memory store."""
    _, t = _make_fake_backend("")
    return t


@pytest.fixture
def tool_with_content() -> tuple[list[str], ClipboardTool]:
    """Tool whose fake clipboard already contains 'hello world'."""
    return _make_fake_backend("hello world")


# ══════════════════════════════════════════════════════════════════════════════
# Identity
# ══════════════════════════════════════════════════════════════════════════════

class TestClipboardToolIdentity:
    """ClipboardTool exposes a stable name and a useful description."""

    def test_name_is_clipboard(self, tool: ClipboardTool) -> None:
        assert tool.name == "clipboard"

    def test_description_is_non_empty_string(self, tool: ClipboardTool) -> None:
        assert isinstance(tool.description, str)
        assert len(tool.description) > 0

    def test_description_mentions_clipboard_concepts(self, tool: ClipboardTool) -> None:
        desc = tool.description.lower()
        assert "clipboard" in desc or "read" in desc or "write" in desc

    def test_is_base_tool(self, tool: ClipboardTool) -> None:
        assert isinstance(tool, BaseTool)

    def test_execute_returns_tool_result_on_read(self, tool: ClipboardTool) -> None:
        result = tool.execute({"operation": "read"})
        assert isinstance(result, ToolResult)

    def test_execute_returns_tool_result_on_write(self, tool: ClipboardTool) -> None:
        result = tool.execute({"operation": "write", "text": "test"})
        assert isinstance(result, ToolResult)

    def test_tool_name_stamped_on_success(self, tool: ClipboardTool) -> None:
        result = tool.execute({"operation": "read"})
        assert result.tool_name == "clipboard"

    def test_tool_name_stamped_on_failure(self, tool: ClipboardTool) -> None:
        result = tool.execute({})
        assert result.success is False
        assert result.tool_name == "clipboard"

    def test_supported_operations_set_contains_read(self) -> None:
        assert "read" in _SUPPORTED_OPERATIONS

    def test_supported_operations_set_contains_write(self) -> None:
        assert "write" in _SUPPORTED_OPERATIONS

    def test_max_write_length_is_one_mib(self) -> None:
        assert _MAX_WRITE_LENGTH == 1_048_576


# ══════════════════════════════════════════════════════════════════════════════
# Dispatch
# ══════════════════════════════════════════════════════════════════════════════

class TestClipboardToolDispatch:
    """Operation routing — bad / missing / unknown operations return failures."""

    def test_missing_operation_key_returns_failure(self, tool: ClipboardTool) -> None:
        result = tool.execute({})
        assert result.success is False
        assert "operation" in result.error.lower()

    def test_empty_string_operation_returns_failure(self, tool: ClipboardTool) -> None:
        result = tool.execute({"operation": ""})
        assert result.success is False

    def test_whitespace_only_operation_returns_failure(self, tool: ClipboardTool) -> None:
        result = tool.execute({"operation": "   "})
        assert result.success is False

    def test_non_string_operation_returns_failure(self, tool: ClipboardTool) -> None:
        result = tool.execute({"operation": 42})
        assert result.success is False

    def test_none_operation_returns_failure(self, tool: ClipboardTool) -> None:
        result = tool.execute({"operation": None})
        assert result.success is False

    def test_unknown_operation_returns_failure(self, tool: ClipboardTool) -> None:
        result = tool.execute({"operation": "clear"})
        assert result.success is False

    def test_unknown_operation_error_contains_operation_name(self, tool: ClipboardTool) -> None:
        result = tool.execute({"operation": "explode"})
        assert "explode" in result.error

    def test_unknown_operation_error_lists_supported_ops(self, tool: ClipboardTool) -> None:
        result = tool.execute({"operation": "explode"})
        assert "read" in result.error or "write" in result.error

    def test_unknown_operation_metadata_contains_operation(self, tool: ClipboardTool) -> None:
        result = tool.execute({"operation": "bad_op"})
        assert result.metadata.get("operation") == "bad_op"

    def test_dispatch_never_raises(self, tool: ClipboardTool) -> None:
        """execute() must never surface an exception for any operation value."""
        for bad_op in ["", "  ", None, 0, "DELETE_ALL", "read clipboard", True]:
            try:
                tool.execute({"operation": bad_op})
            except Exception as exc:
                pytest.fail(f"execute() raised for operation={bad_op!r}: {exc}")

    def test_unknown_operation_does_not_touch_clipboard(self) -> None:
        store, tool = _make_fake_backend("untouched")
        tool.execute({"operation": "nuke"})
        assert store[0] == "untouched"


# ══════════════════════════════════════════════════════════════════════════════
# read — happy path
# ══════════════════════════════════════════════════════════════════════════════

class TestClipboardToolRead:
    """read operation: happy path, empty clipboard, output type, metadata."""

    def test_read_returns_success(self, tool: ClipboardTool) -> None:
        result = tool.execute({"operation": "read"})
        assert result.success is True

    def test_read_output_is_string(self, tool: ClipboardTool) -> None:
        result = tool.execute({"operation": "read"})
        assert isinstance(result.output, str)

    def test_read_returns_clipboard_contents(self) -> None:
        store, tool = _make_fake_backend("PAIOS clipboard contents")
        result = tool.execute({"operation": "read"})
        assert result.output == "PAIOS clipboard contents"

    def test_read_empty_clipboard_returns_empty_string(self) -> None:
        _, tool = _make_fake_backend("")
        result = tool.execute({"operation": "read"})
        assert result.success is True
        assert result.output == ""

    def test_read_empty_clipboard_is_not_an_error(self) -> None:
        _, tool = _make_fake_backend("")
        result = tool.execute({"operation": "read"})
        assert result.success is True
        assert not result.error

    def test_read_multiline_content(self) -> None:
        content = "line1\nline2\nline3"
        _, tool = _make_fake_backend(content)
        result = tool.execute({"operation": "read"})
        assert result.output == content

    def test_read_unicode_content(self) -> None:
        content = "こんにちは 🎉 αβγ"
        _, tool = _make_fake_backend(content)
        result = tool.execute({"operation": "read"})
        assert result.output == content

    def test_read_whitespace_only_content(self) -> None:
        _, tool = _make_fake_backend("   \t\n  ")
        result = tool.execute({"operation": "read"})
        assert result.success is True

    def test_read_large_clipboard(self) -> None:
        large = "X" * 100_000
        _, tool = _make_fake_backend(large)
        result = tool.execute({"operation": "read"})
        assert result.success is True
        assert len(result.output) == 100_000

    def test_read_extra_keys_are_ignored(self, tool: ClipboardTool) -> None:
        result = tool.execute({"operation": "read", "surprise": "value"})
        assert result.success is True

    # ── metadata ─────────────────────────────────────────────────────────────

    def test_read_metadata_operation_is_read(self, tool: ClipboardTool) -> None:
        result = tool.execute({"operation": "read"})
        assert result.metadata["operation"] == "read"

    def test_read_metadata_contains_length(self, tool: ClipboardTool) -> None:
        result = tool.execute({"operation": "read"})
        assert "length" in result.metadata
        assert isinstance(result.metadata["length"], int)

    def test_read_metadata_length_matches_output(self) -> None:
        _, tool = _make_fake_backend("hello")
        result = tool.execute({"operation": "read"})
        assert result.metadata["length"] == 5

    def test_read_metadata_contains_is_empty(self, tool: ClipboardTool) -> None:
        result = tool.execute({"operation": "read"})
        assert "is_empty" in result.metadata
        assert isinstance(result.metadata["is_empty"], bool)

    def test_read_metadata_is_empty_true_when_empty(self) -> None:
        _, tool = _make_fake_backend("")
        result = tool.execute({"operation": "read"})
        assert result.metadata["is_empty"] is True

    def test_read_metadata_is_empty_false_when_nonempty(self) -> None:
        _, tool = _make_fake_backend("content")
        result = tool.execute({"operation": "read"})
        assert result.metadata["is_empty"] is False

    def test_read_metadata_length_zero_when_empty(self) -> None:
        _, tool = _make_fake_backend("")
        result = tool.execute({"operation": "read"})
        assert result.metadata["length"] == 0


# ══════════════════════════════════════════════════════════════════════════════
# read — backend failures
# ══════════════════════════════════════════════════════════════════════════════

class TestClipboardToolReadBackend:
    """Backend unavailable: PyperclipException on paste surfaces as failure."""

    def _tool_that_raises_on_paste(self) -> ClipboardTool:
        return ClipboardTool(
            paste_fn=lambda: (_ for _ in ()).throw(
                pyperclip.PyperclipException("No clipboard available")
            ),
        )

    def test_pyperclip_exception_on_read_returns_failure(self) -> None:
        tool = ClipboardTool(
            paste_fn=lambda: (_ for _ in ()).throw(
                pyperclip.PyperclipException("No display server")
            ),
        )
        result = tool.execute({"operation": "read"})
        assert result.success is False

    def test_pyperclip_exception_on_read_error_mentions_clipboard(self) -> None:
        tool = ClipboardTool(
            paste_fn=lambda: (_ for _ in ()).throw(
                pyperclip.PyperclipException("xclip not found")
            ),
        )
        result = tool.execute({"operation": "read"})
        assert "clipboard" in result.error.lower() or "xclip" in result.error.lower()

    def test_pyperclip_exception_on_read_metadata_has_operation(self) -> None:
        def bad_paste() -> str:
            raise pyperclip.PyperclipException("headless")
        tool = ClipboardTool(paste_fn=bad_paste)
        result = tool.execute({"operation": "read"})
        assert result.success is False
        assert result.metadata.get("operation") == "read"

    def test_pyperclip_exception_on_read_suggests_fix(self) -> None:
        def bad_paste() -> str:
            raise pyperclip.PyperclipException("no X")
        tool = ClipboardTool(paste_fn=bad_paste)
        result = tool.execute({"operation": "read"})
        # The docstring says the error should mention xclip/xsel or display server
        assert "xclip" in result.error.lower() or "xsel" in result.error.lower() \
            or "display" in result.error.lower() or "wsl" in result.error.lower()


# ══════════════════════════════════════════════════════════════════════════════
# write — happy path
# ══════════════════════════════════════════════════════════════════════════════

class TestClipboardToolWrite:
    """write operation: happy path, confirmation message, empty text, overwrite."""

    def test_write_returns_success(self, tool: ClipboardTool) -> None:
        result = tool.execute({"operation": "write", "text": "hello"})
        assert result.success is True

    def test_write_stores_text_in_backend(self) -> None:
        store, tool = _make_fake_backend("")
        tool.execute({"operation": "write", "text": "stored value"})
        assert store[0] == "stored value"

    def test_write_output_is_confirmation_string(self, tool: ClipboardTool) -> None:
        result = tool.execute({"operation": "write", "text": "hello"})
        assert isinstance(result.output, str)
        assert len(result.output) > 0

    def test_write_output_mentions_character_count(self, tool: ClipboardTool) -> None:
        result = tool.execute({"operation": "write", "text": "hello"})
        assert "5" in result.output

    def test_write_empty_string_is_allowed(self, tool: ClipboardTool) -> None:
        """Clearing the clipboard is a legitimate action."""
        result = tool.execute({"operation": "write", "text": ""})
        assert result.success is True

    def test_write_empty_string_stores_empty(self) -> None:
        store, tool = _make_fake_backend("old content")
        tool.execute({"operation": "write", "text": ""})
        assert store[0] == ""

    def test_write_overwrites_existing_content(self) -> None:
        store, tool = _make_fake_backend("old")
        tool.execute({"operation": "write", "text": "new"})
        assert store[0] == "new"

    def test_write_then_read_round_trip(self) -> None:
        store, tool = _make_fake_backend("")
        tool.execute({"operation": "write", "text": "round trip"})
        result = tool.execute({"operation": "read"})
        assert result.output == "round trip"

    def test_write_multiline_text(self, tool: ClipboardTool) -> None:
        result = tool.execute({"operation": "write", "text": "line1\nline2\n"})
        assert result.success is True

    def test_write_unicode_text(self) -> None:
        store, tool = _make_fake_backend("")
        tool.execute({"operation": "write", "text": "日本語 🚀"})
        assert store[0] == "日本語 🚀"

    def test_write_singular_character_message(self, tool: ClipboardTool) -> None:
        result = tool.execute({"operation": "write", "text": "X"})
        assert result.success is True
        # Singular: "1 character"
        assert "1" in result.output
        assert "character" in result.output.lower()

    def test_write_plural_characters_message(self, tool: ClipboardTool) -> None:
        result = tool.execute({"operation": "write", "text": "hello"})
        assert result.success is True
        # Plural: "5 characters"
        assert "characters" in result.output.lower()

    def test_write_extra_keys_are_ignored(self, tool: ClipboardTool) -> None:
        result = tool.execute({"operation": "write", "text": "ok", "bonus": 99})
        assert result.success is True

    def test_write_at_max_length_succeeds(self, tool: ClipboardTool) -> None:
        text = "A" * _MAX_WRITE_LENGTH
        result = tool.execute({"operation": "write", "text": text})
        assert result.success is True

    # ── metadata ─────────────────────────────────────────────────────────────

    def test_write_metadata_operation_is_write(self, tool: ClipboardTool) -> None:
        result = tool.execute({"operation": "write", "text": "x"})
        assert result.metadata["operation"] == "write"

    def test_write_metadata_contains_length(self, tool: ClipboardTool) -> None:
        result = tool.execute({"operation": "write", "text": "hello"})
        assert "length" in result.metadata
        assert isinstance(result.metadata["length"], int)

    def test_write_metadata_length_matches_text(self, tool: ClipboardTool) -> None:
        result = tool.execute({"operation": "write", "text": "hello"})
        assert result.metadata["length"] == 5

    def test_write_metadata_length_zero_for_empty_text(self, tool: ClipboardTool) -> None:
        result = tool.execute({"operation": "write", "text": ""})
        assert result.metadata["length"] == 0


# ══════════════════════════════════════════════════════════════════════════════
# write — parameter validation
# ══════════════════════════════════════════════════════════════════════════════

class TestClipboardToolWriteValidation:
    """Type validation and boundary checks for the 'text' parameter."""

    def test_missing_text_key_returns_failure(self, tool: ClipboardTool) -> None:
        result = tool.execute({"operation": "write"})
        assert result.success is False
        assert "text" in result.error.lower()

    def test_missing_text_metadata_has_operation(self, tool: ClipboardTool) -> None:
        result = tool.execute({"operation": "write"})
        assert result.metadata.get("operation") == "write"

    def test_none_text_returns_failure(self, tool: ClipboardTool) -> None:
        result = tool.execute({"operation": "write", "text": None})
        assert result.success is False

    def test_integer_text_returns_failure(self, tool: ClipboardTool) -> None:
        result = tool.execute({"operation": "write", "text": 42})
        assert result.success is False
        assert "string" in result.error.lower() or "str" in result.error.lower()

    def test_list_text_returns_failure(self, tool: ClipboardTool) -> None:
        result = tool.execute({"operation": "write", "text": ["a", "b"]})
        assert result.success is False

    def test_dict_text_returns_failure(self, tool: ClipboardTool) -> None:
        result = tool.execute({"operation": "write", "text": {"key": "val"}})
        assert result.success is False

    def test_bool_text_returns_failure(self, tool: ClipboardTool) -> None:
        result = tool.execute({"operation": "write", "text": True})
        assert result.success is False

    def test_float_text_returns_failure(self, tool: ClipboardTool) -> None:
        result = tool.execute({"operation": "write", "text": 3.14})
        assert result.success is False

    def test_wrong_type_error_mentions_type(self, tool: ClipboardTool) -> None:
        result = tool.execute({"operation": "write", "text": 99})
        assert "int" in result.error.lower() or "'int'" in result.error.lower()


# ══════════════════════════════════════════════════════════════════════════════
# write — maximum length enforcement
# ══════════════════════════════════════════════════════════════════════════════

class TestClipboardToolMaxWriteLength:
    """Max write length: 1 MiB boundary is strictly enforced."""

    def test_text_one_over_max_returns_failure(self, tool: ClipboardTool) -> None:
        text = "B" * (_MAX_WRITE_LENGTH + 1)
        result = tool.execute({"operation": "write", "text": text})
        assert result.success is False

    def test_overlong_error_mentions_length(self, tool: ClipboardTool) -> None:
        text = "C" * (_MAX_WRITE_LENGTH + 1)
        result = tool.execute({"operation": "write", "text": text})
        assert str(_MAX_WRITE_LENGTH + 1) in result.error or "1,048" in result.error

    def test_overlong_error_mentions_maximum(self, tool: ClipboardTool) -> None:
        text = "D" * (_MAX_WRITE_LENGTH + 100)
        result = tool.execute({"operation": "write", "text": text})
        assert "maximum" in result.error.lower() or "1 mib" in result.error.lower() \
            or str(_MAX_WRITE_LENGTH) in result.error

    def test_overlong_metadata_has_operation(self, tool: ClipboardTool) -> None:
        text = "E" * (_MAX_WRITE_LENGTH + 1)
        result = tool.execute({"operation": "write", "text": text})
        assert result.metadata.get("operation") == "write"

    def test_overlong_metadata_has_length(self, tool: ClipboardTool) -> None:
        n = _MAX_WRITE_LENGTH + 50
        text = "F" * n
        result = tool.execute({"operation": "write", "text": text})
        assert result.metadata.get("length") == n

    def test_overlong_does_not_write_to_clipboard(self) -> None:
        store, tool = _make_fake_backend("safe")
        text = "G" * (_MAX_WRITE_LENGTH + 1)
        tool.execute({"operation": "write", "text": text})
        # The clipboard must remain untouched
        assert store[0] == "safe"

    def test_text_exactly_at_max_succeeds(self, tool: ClipboardTool) -> None:
        text = "H" * _MAX_WRITE_LENGTH
        result = tool.execute({"operation": "write", "text": text})
        assert result.success is True

    def test_text_well_below_max_succeeds(self, tool: ClipboardTool) -> None:
        result = tool.execute({"operation": "write", "text": "short text"})
        assert result.success is True


# ══════════════════════════════════════════════════════════════════════════════
# write — backend failures
# ══════════════════════════════════════════════════════════════════════════════

class TestClipboardToolWriteBackend:
    """Backend unavailable: PyperclipException on copy surfaces as failure."""

    def test_pyperclip_exception_on_write_returns_failure(self) -> None:
        def bad_copy(text: str) -> None:
            raise pyperclip.PyperclipException("No clipboard")
        tool = ClipboardTool(copy_fn=bad_copy, paste_fn=lambda: "")
        result = tool.execute({"operation": "write", "text": "hello"})
        assert result.success is False

    def test_pyperclip_exception_on_write_error_mentions_clipboard(self) -> None:
        def bad_copy(text: str) -> None:
            raise pyperclip.PyperclipException("wl-copy not found")
        tool = ClipboardTool(copy_fn=bad_copy, paste_fn=lambda: "")
        result = tool.execute({"operation": "write", "text": "test"})
        assert "clipboard" in result.error.lower() or "wl-copy" in result.error.lower()

    def test_pyperclip_exception_on_write_metadata_has_operation(self) -> None:
        def bad_copy(text: str) -> None:
            raise pyperclip.PyperclipException("fail")
        tool = ClipboardTool(copy_fn=bad_copy, paste_fn=lambda: "")
        result = tool.execute({"operation": "write", "text": "x"})
        assert result.success is False
        assert result.metadata.get("operation") == "write"

    def test_pyperclip_exception_on_write_suggests_fix(self) -> None:
        def bad_copy(text: str) -> None:
            raise pyperclip.PyperclipException("headless")
        tool = ClipboardTool(copy_fn=bad_copy, paste_fn=lambda: "")
        result = tool.execute({"operation": "write", "text": "x"})
        # Same fix hints as read: xclip/xsel/display/WSL
        assert "xclip" in result.error.lower() or "xsel" in result.error.lower() \
            or "display" in result.error.lower() or "wsl" in result.error.lower()


# ══════════════════════════════════════════════════════════════════════════════
# Logging behaviour
# ══════════════════════════════════════════════════════════════════════════════

class TestClipboardToolLogging:
    """
    DEBUG logging is emitted for read and write.
    Clipboard text content is NEVER logged — only the character count.
    """

    def test_read_emits_debug_log(self) -> None:
        _, tool = _make_fake_backend("secret_password")
        with patch("paios.tools.clipboard.log") as mock_log:
            tool.execute({"operation": "read"})
        mock_log.debug.assert_called_once()

    def test_write_emits_debug_log(self, tool: ClipboardTool) -> None:
        with patch("paios.tools.clipboard.log") as mock_log:
            tool.execute({"operation": "write", "text": "api_key_value"})
        mock_log.debug.assert_called_once()

    def test_read_log_does_not_include_text_content(self) -> None:
        sensitive = "super_secret_password_12345"
        _, tool = _make_fake_backend(sensitive)
        with patch("paios.tools.clipboard.log") as mock_log:
            tool.execute({"operation": "read"})
        # Build all args/kwargs that were passed to log.debug
        call_args = mock_log.debug.call_args
        all_args_str = str(call_args)
        assert sensitive not in all_args_str

    def test_write_log_does_not_include_text_content(self) -> None:
        sensitive = "my_api_key_secret_xyz"
        _, tool = _make_fake_backend("")
        with patch("paios.tools.clipboard.log") as mock_log:
            tool.execute({"operation": "write", "text": sensitive})
        call_args = mock_log.debug.call_args
        all_args_str = str(call_args)
        assert sensitive not in all_args_str

    def test_read_log_includes_length(self) -> None:
        _, tool = _make_fake_backend("hello")
        with patch("paios.tools.clipboard.log") as mock_log:
            tool.execute({"operation": "read"})
        call_args = mock_log.debug.call_args
        # length=5 should appear somewhere in the logged kwargs
        kwargs = call_args.kwargs if call_args.kwargs else {}
        assert kwargs.get("length") == 5 or "5" in str(call_args)

    def test_write_log_includes_length(self) -> None:
        _, tool = _make_fake_backend("")
        with patch("paios.tools.clipboard.log") as mock_log:
            tool.execute({"operation": "write", "text": "hello"})
        call_args = mock_log.debug.call_args
        kwargs = call_args.kwargs if call_args.kwargs else {}
        assert kwargs.get("length") == 5 or "5" in str(call_args)

    def test_failed_backend_does_not_log_content(self) -> None:
        sensitive = "sensitive_content"

        def bad_paste() -> str:
            raise pyperclip.PyperclipException("no clipboard")

        tool = ClipboardTool(paste_fn=bad_paste)
        with patch("paios.tools.clipboard.log") as mock_log:
            tool.execute({"operation": "read"})
        # If debug was somehow called, ensure content isn't in there
        if mock_log.debug.called:
            call_args_str = str(mock_log.debug.call_args)
            assert sensitive not in call_args_str


# ══════════════════════════════════════════════════════════════════════════════
# Instance isolation
# ══════════════════════════════════════════════════════════════════════════════

class TestClipboardToolIsolation:
    """Two ClipboardTool instances with separate backends do not share state."""

    def test_two_instances_have_independent_stores(self) -> None:
        store_a, tool_a = _make_fake_backend("A content")
        store_b, tool_b = _make_fake_backend("B content")

        result_a = tool_a.execute({"operation": "read"})
        result_b = tool_b.execute({"operation": "read"})

        assert result_a.output == "A content"
        assert result_b.output == "B content"

    def test_write_to_one_does_not_affect_other(self) -> None:
        store_a, tool_a = _make_fake_backend("original A")
        store_b, tool_b = _make_fake_backend("original B")

        tool_a.execute({"operation": "write", "text": "modified A"})

        result_b = tool_b.execute({"operation": "read"})
        assert result_b.output == "original B"

    def test_backend_exception_in_one_does_not_affect_other(self) -> None:
        def bad_paste() -> str:
            raise pyperclip.PyperclipException("broken")

        tool_broken = ClipboardTool(paste_fn=bad_paste)
        _, tool_good = _make_fake_backend("good content")

        result_broken = tool_broken.execute({"operation": "read"})
        result_good = tool_good.execute({"operation": "read"})

        assert result_broken.success is False
        assert result_good.success is True
        assert result_good.output == "good content"

    def test_multiple_writes_accumulate_correctly(self) -> None:
        store, tool = _make_fake_backend("")
        tool.execute({"operation": "write", "text": "first"})
        tool.execute({"operation": "write", "text": "second"})
        tool.execute({"operation": "write", "text": "third"})
        result = tool.execute({"operation": "read"})
        assert result.output == "third"

    def test_each_tool_uses_its_own_copy_fn(self) -> None:
        calls_a: list[str] = []
        calls_b: list[str] = []

        tool_a = ClipboardTool(
            copy_fn=lambda t: calls_a.append(t),
            paste_fn=lambda: "",
        )
        tool_b = ClipboardTool(
            copy_fn=lambda t: calls_b.append(t),
            paste_fn=lambda: "",
        )

        tool_a.execute({"operation": "write", "text": "for A"})
        tool_b.execute({"operation": "write", "text": "for B"})

        assert calls_a == ["for A"]
        assert calls_b == ["for B"]

    def test_default_constructor_uses_pyperclip(self) -> None:
        """Production (no-arg) construction binds pyperclip functions."""
        tool = ClipboardTool()
        assert tool._copy_fn is pyperclip.copy
        assert tool._paste_fn is pyperclip.paste


# ══════════════════════════════════════════════════════════════════════════════
# ToolRegistry integration
# ══════════════════════════════════════════════════════════════════════════════

class TestClipboardToolRegistration:
    """ClipboardTool plugs into ToolRegistry without any special casing."""

    def test_registers_under_clipboard_name(self) -> None:
        registry = ToolRegistry()
        _, tool = _make_fake_backend("")
        registry.register(tool)
        assert registry.is_registered("clipboard")

    def test_read_executes_through_registry(self) -> None:
        store, tool = _make_fake_backend("via registry")
        registry = ToolRegistry()
        registry.register(tool)
        result = registry.execute("clipboard", {"operation": "read"})
        assert result.success is True
        assert result.output == "via registry"

    def test_write_executes_through_registry(self) -> None:
        store, tool = _make_fake_backend("")
        registry = ToolRegistry()
        registry.register(tool)
        result = registry.execute("clipboard", {"operation": "write", "text": "registry write"})
        assert result.success is True
        assert store[0] == "registry write"

    def test_registry_stamps_tool_name_on_read(self) -> None:
        _, tool = _make_fake_backend("")
        registry = ToolRegistry()
        registry.register(tool)
        result = registry.execute("clipboard", {"operation": "read"})
        assert result.tool_name == "clipboard"

    def test_registry_stamps_tool_name_on_write(self) -> None:
        _, tool = _make_fake_backend("")
        registry = ToolRegistry()
        registry.register(tool)
        result = registry.execute("clipboard", {"operation": "write", "text": "x"})
        assert result.tool_name == "clipboard"

    def test_registry_stamps_tool_name_on_failure(self) -> None:
        _, tool = _make_fake_backend("")
        registry = ToolRegistry()
        registry.register(tool)
        result = registry.execute("clipboard", {"operation": "bad_op"})
        assert result.success is False
        assert result.tool_name == "clipboard"

    def test_cannot_register_twice(self) -> None:
        registry = ToolRegistry()
        _, tool_a = _make_fake_backend("")
        _, tool_b = _make_fake_backend("")
        registry.register(tool_a)
        with pytest.raises(DuplicateToolError):
            registry.register(tool_b)

    def test_appears_in_list_tools(self) -> None:
        registry = ToolRegistry()
        _, tool = _make_fake_backend("")
        registry.register(tool)
        names = [t["name"] for t in registry.list_tools()]
        assert "clipboard" in names

    def test_write_then_read_round_trip_through_registry(self) -> None:
        store, tool = _make_fake_backend("")
        registry = ToolRegistry()
        registry.register(tool)
        registry.execute("clipboard", {"operation": "write", "text": "round trip"})
        result = registry.execute("clipboard", {"operation": "read"})
        assert result.output == "round trip"

    def test_backend_failure_propagated_through_registry(self) -> None:
        def bad_paste() -> str:
            raise pyperclip.PyperclipException("headless CI")
        tool = ClipboardTool(paste_fn=bad_paste)
        registry = ToolRegistry()
        registry.register(tool)
        result = registry.execute("clipboard", {"operation": "read"})
        assert result.success is False
