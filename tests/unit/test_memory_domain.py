"""
tests/unit/test_memory_domain.py

Comprehensive unit tests for core/domain/memory.py:
    - MemoryEntry  (dataclass, is_persisted, __repr__)
    - SessionRecord (dataclass, is_active, is_persisted, duration_seconds, __repr__)

All tests are pure Python — no database, no network, no filesystem I/O.
No fixtures are needed; every test constructs its own objects.

Test structure:
    TestMemoryEntryDefaults         — field defaults are correct and safe
    TestMemoryEntryRequired         — entry_type and content are required
    TestMemoryEntryIsPersisted      — id == 0 → not persisted; id > 0 → persisted
    TestMemoryEntryMetadata         — metadata defaults to empty dict, not shared
    TestMemoryEntryCreatedAt        — created_at defaults to None
    TestMemoryEntryRepr             — __repr__ includes key fields
    TestMemoryEntryFullyPopulated   — all fields round-trip correctly

    TestSessionRecordDefaults       — field defaults are correct and safe
    TestSessionRecordIsActive       — ended_at None → active; set → closed
    TestSessionRecordIsPersisted    — id == 0 → not persisted; id > 0 → persisted
    TestSessionRecordDuration       — duration_seconds happy path and edge cases
    TestSessionRecordRepr           — __repr__ includes key fields
    TestSessionRecordFullyPopulated — all fields round-trip correctly
"""

from __future__ import annotations

import datetime
import pytest

from paios.core.domain.memory import MemoryEntry, SessionRecord


_UTC = datetime.timezone.utc


def _dt(year: int = 2025, month: int = 1, day: int = 1, hour: int = 0) -> datetime.datetime:
    """Helper: return a UTC-aware datetime."""
    return datetime.datetime(year, month, day, hour, tzinfo=_UTC)


# ── MemoryEntry ───────────────────────────────────────────────────────────────

class TestMemoryEntryDefaults:
    """MemoryEntry default values are correct and do not share mutable state."""

    def test_source_defaults_to_empty_string(self) -> None:
        e = MemoryEntry(entry_type="fact", content="hello")
        assert e.source == ""

    def test_correlation_id_defaults_to_empty_string(self) -> None:
        e = MemoryEntry(entry_type="fact", content="hello")
        assert e.correlation_id == ""

    def test_metadata_defaults_to_empty_dict(self) -> None:
        e = MemoryEntry(entry_type="fact", content="hello")
        assert e.metadata == {}

    def test_metadata_is_not_shared_between_instances(self) -> None:
        a = MemoryEntry(entry_type="fact", content="A")
        b = MemoryEntry(entry_type="fact", content="B")
        a.metadata["key"] = "value"
        assert "key" not in b.metadata

    def test_session_id_defaults_to_none(self) -> None:
        e = MemoryEntry(entry_type="fact", content="hello")
        assert e.session_id is None

    def test_created_at_defaults_to_none(self) -> None:
        e = MemoryEntry(entry_type="fact", content="hello")
        assert e.created_at is None

    def test_id_defaults_to_zero(self) -> None:
        e = MemoryEntry(entry_type="fact", content="hello")
        assert e.id == 0


class TestMemoryEntryIsPersisted:
    """is_persisted() returns True only when id > 0."""

    def test_is_not_persisted_when_id_is_zero(self) -> None:
        e = MemoryEntry(entry_type="fact", content="hello")
        assert e.is_persisted() is False

    def test_is_persisted_when_id_is_positive(self) -> None:
        e = MemoryEntry(entry_type="fact", content="hello", id=1)
        assert e.is_persisted() is True

    def test_is_persisted_with_large_id(self) -> None:
        e = MemoryEntry(entry_type="fact", content="hello", id=99999)
        assert e.is_persisted() is True


class TestMemoryEntryMetadata:
    """metadata field stores and retrieves arbitrary key/value pairs."""

    def test_metadata_can_hold_string_values(self) -> None:
        e = MemoryEntry(entry_type="fact", content="x", metadata={"key": "value"})
        assert e.metadata["key"] == "value"

    def test_metadata_can_hold_nested_dict(self) -> None:
        nested = {"outer": {"inner": 42}}
        e = MemoryEntry(entry_type="fact", content="x", metadata=nested)
        assert e.metadata["outer"]["inner"] == 42

    def test_metadata_can_hold_list_values(self) -> None:
        e = MemoryEntry(entry_type="fact", content="x", metadata={"items": [1, 2, 3]})
        assert e.metadata["items"] == [1, 2, 3]


class TestMemoryEntryCreatedAt:
    """created_at stores and round-trips timezone-aware datetimes."""

    def test_created_at_can_be_set_to_utc_datetime(self) -> None:
        ts = _dt(2025, 6, 15, 12)
        e = MemoryEntry(entry_type="fact", content="x", created_at=ts)
        assert e.created_at == ts

    def test_created_at_preserves_timezone(self) -> None:
        ts = _dt(2025, 6, 15, 12)
        e = MemoryEntry(entry_type="fact", content="x", created_at=ts)
        assert e.created_at.tzinfo == _UTC


class TestMemoryEntryRepr:
    """__repr__ includes the key identifying fields."""

    def test_repr_contains_id(self) -> None:
        e = MemoryEntry(entry_type="conversation", content="hello", id=42)
        assert "42" in repr(e)

    def test_repr_contains_entry_type(self) -> None:
        e = MemoryEntry(entry_type="conversation", content="hello")
        assert "conversation" in repr(e)

    def test_repr_contains_source(self) -> None:
        e = MemoryEntry(entry_type="fact", content="x", source="cli")
        assert "cli" in repr(e)

    def test_repr_unsaved_shows_unsaved(self) -> None:
        e = MemoryEntry(entry_type="fact", content="x")
        assert "unsaved" in repr(e)

    def test_repr_saved_shows_timestamp(self) -> None:
        ts = _dt(2025, 1, 1)
        e = MemoryEntry(entry_type="fact", content="x", created_at=ts, id=1)
        assert "2025" in repr(e)


class TestMemoryEntryFullyPopulated:
    """All fields can be set and retrieved correctly."""

    def test_all_fields_round_trip(self) -> None:
        ts = _dt(2025, 3, 10, 9)
        e = MemoryEntry(
            id=7,
            entry_type="tool_result",
            content="Calculator returned 42.",
            source="orchestrator",
            correlation_id="abc-123",
            metadata={"tool": "calculator", "expression": "6*7"},
            session_id=3,
            created_at=ts,
        )
        assert e.id == 7
        assert e.entry_type == "tool_result"
        assert e.content == "Calculator returned 42."
        assert e.source == "orchestrator"
        assert e.correlation_id == "abc-123"
        assert e.metadata["tool"] == "calculator"
        assert e.session_id == 3
        assert e.created_at == ts


# ── SessionRecord ─────────────────────────────────────────────────────────────

class TestSessionRecordDefaults:
    """SessionRecord default values are correct."""

    def test_ended_at_defaults_to_none(self) -> None:
        r = SessionRecord(started_at=_dt(), user_name="Subbu")
        assert r.ended_at is None

    def test_turn_count_defaults_to_zero(self) -> None:
        r = SessionRecord(started_at=_dt(), user_name="Subbu")
        assert r.turn_count == 0

    def test_notes_defaults_to_empty_string(self) -> None:
        r = SessionRecord(started_at=_dt(), user_name="Subbu")
        assert r.notes == ""

    def test_id_defaults_to_zero(self) -> None:
        r = SessionRecord(started_at=_dt(), user_name="Subbu")
        assert r.id == 0


class TestSessionRecordIsActive:
    """is_active returns True only when ended_at is None."""

    def test_is_active_when_ended_at_is_none(self) -> None:
        r = SessionRecord(started_at=_dt(), user_name="Subbu")
        assert r.is_active is True

    def test_is_not_active_when_ended_at_is_set(self) -> None:
        r = SessionRecord(
            started_at=_dt(hour=9),
            ended_at=_dt(hour=10),
            user_name="Subbu",
        )
        assert r.is_active is False


class TestSessionRecordIsPersisted:
    """is_persisted returns True only when id > 0."""

    def test_is_not_persisted_when_id_is_zero(self) -> None:
        r = SessionRecord(started_at=_dt(), user_name="Subbu")
        assert r.is_persisted is False

    def test_is_persisted_when_id_is_positive(self) -> None:
        r = SessionRecord(started_at=_dt(), user_name="Subbu", id=1)
        assert r.is_persisted is True


class TestSessionRecordDuration:
    """duration_seconds returns elapsed seconds or None correctly."""

    def test_returns_none_when_still_active(self) -> None:
        r = SessionRecord(started_at=_dt(), user_name="Subbu")
        assert r.duration_seconds is None

    def test_returns_correct_seconds(self) -> None:
        start = _dt(hour=9)
        end = datetime.datetime(2025, 1, 1, 10, 30, tzinfo=_UTC)  # 90 minutes later
        r = SessionRecord(started_at=start, ended_at=end, user_name="Subbu")
        assert r.duration_seconds == pytest.approx(5400.0)

    def test_returns_zero_for_instant_session(self) -> None:
        ts = _dt(hour=9)
        r = SessionRecord(started_at=ts, ended_at=ts, user_name="Subbu")
        assert r.duration_seconds == pytest.approx(0.0)

    def test_returns_positive_for_multi_hour_session(self) -> None:
        start = _dt(2025, 1, 1, 8)
        end = _dt(2025, 1, 1, 20)
        r = SessionRecord(started_at=start, ended_at=end, user_name="Subbu")
        assert r.duration_seconds == pytest.approx(43200.0)  # 12 hours


class TestSessionRecordRepr:
    """__repr__ includes key identifying fields."""

    def test_repr_contains_id(self) -> None:
        r = SessionRecord(started_at=_dt(), user_name="Subbu", id=5)
        assert "5" in repr(r)

    def test_repr_contains_user_name(self) -> None:
        r = SessionRecord(started_at=_dt(), user_name="Subbu")
        assert "Subbu" in repr(r)

    def test_repr_shows_active_for_open_session(self) -> None:
        r = SessionRecord(started_at=_dt(), user_name="Subbu")
        assert "active" in repr(r)

    def test_repr_shows_closed_for_finished_session(self) -> None:
        r = SessionRecord(started_at=_dt(hour=9), ended_at=_dt(hour=10), user_name="Subbu")
        assert "closed" in repr(r)

    def test_repr_contains_turn_count(self) -> None:
        r = SessionRecord(started_at=_dt(), user_name="Subbu", turn_count=7)
        assert "7" in repr(r)


class TestSessionRecordFullyPopulated:
    """All fields can be set and retrieved correctly."""

    def test_all_fields_round_trip(self) -> None:
        start = _dt(2025, 4, 1, 8)
        end = _dt(2025, 4, 1, 10)
        r = SessionRecord(
            id=12,
            started_at=start,
            ended_at=end,
            turn_count=15,
            user_name="Subbu",
            notes="Productive session.",
        )
        assert r.id == 12
        assert r.started_at == start
        assert r.ended_at == end
        assert r.turn_count == 15
        assert r.user_name == "Subbu"
        assert r.notes == "Productive session."
        assert r.is_active is False
        assert r.is_persisted is True
