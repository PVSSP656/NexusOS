"""
tests/unit/test_sqlite_memory.py

Comprehensive unit tests for adapters/memory/sqlite_memory.py:
    SQLiteMemoryAdapter — the concrete SQLite implementation of MemoryPort.

All tests use ``sqlite+aiosqlite:///:memory:`` for an in-memory database.
Each test class gets a freshly initialised adapter via the module-level
``adapter`` fixture — no cross-test state, no filesystem I/O.

Test structure:
    TestSQLiteAdapterInitialise      — initialise() creates tables idempotently
    TestSQLiteAdapterHealthCheck     — health_check() happy path and failure
    TestSQLiteAdapterSaveEntry       — INSERT path, id assigned, created_at set
    TestSQLiteAdapterSaveEntryFields — all fields round-trip through the DB
    TestSQLiteAdapterSaveSession     — INSERT new session, UPDATE existing
    TestSQLiteAdapterSaveSessionStudyDay — study_days row created on session INSERT
    TestSQLiteAdapterGetRecentEntries — limit, type filter, ordering
    TestSQLiteAdapterSearchEntries   — LIKE match, case-insensitivity, empty query
    TestSQLiteAdapterGetSessionHistory — limit, ordering
    TestSQLiteAdapterGetStudyStreak  — streak = 0, streak = 1, multi-day streak,
                                        gap resets streak, exactly-yesterday counts
    TestSQLiteAdapterIsAPort         — isinstance(adapter, MemoryPort)
"""

from __future__ import annotations

import datetime
import pytest

from paios.adapters.memory.sqlite_memory import SQLiteMemoryAdapter
from paios.core.domain.memory import MemoryEntry, SessionRecord
from paios.core.ports.memory import MemoryPort

_UTC = datetime.timezone.utc
_IN_MEMORY_URL = "sqlite+aiosqlite:///:memory:"


def _dt(
    year: int = 2025,
    month: int = 1,
    day: int = 1,
    hour: int = 0,
    minute: int = 0,
    second: int = 0,
) -> datetime.datetime:
    return datetime.datetime(year, month, day, hour, minute, second, tzinfo=_UTC)


# ── Shared fixture ────────────────────────────────────────────────────────────

@pytest.fixture
async def adapter() -> SQLiteMemoryAdapter:
    """Return a fresh, initialised in-memory SQLiteMemoryAdapter."""
    a = SQLiteMemoryAdapter(database_url=_IN_MEMORY_URL)
    await a.initialise()
    return a


# ── Helper to build entries / sessions quickly ────────────────────────────────

def _entry(
    entry_type: str = "fact",
    content: str = "test content",
    source: str = "test",
    **kwargs,
) -> MemoryEntry:
    return MemoryEntry(entry_type=entry_type, content=content, source=source, **kwargs)


def _session(
    started_at: datetime.datetime | None = None,
    user_name: str = "Subbu",
    **kwargs,
) -> SessionRecord:
    return SessionRecord(
        started_at=started_at or _dt(),
        user_name=user_name,
        **kwargs,
    )


# ── Tests ─────────────────────────────────────────────────────────────────────

class TestSQLiteAdapterIsAPort:
    """SQLiteMemoryAdapter satisfies the MemoryPort interface."""

    async def test_isinstance_of_memory_port(self, adapter: SQLiteMemoryAdapter) -> None:
        assert isinstance(adapter, MemoryPort)


class TestSQLiteAdapterInitialise:
    """initialise() creates all tables and is idempotent."""

    async def test_initialise_succeeds(self) -> None:
        a = SQLiteMemoryAdapter(database_url=_IN_MEMORY_URL)
        await a.initialise()  # must not raise
        assert a._initialised is True

    async def test_initialise_is_idempotent(self) -> None:
        a = SQLiteMemoryAdapter(database_url=_IN_MEMORY_URL)
        await a.initialise()
        await a.initialise()  # second call must not raise
        assert a._initialised is True

    async def test_health_check_passes_after_initialise(self) -> None:
        a = SQLiteMemoryAdapter(database_url=_IN_MEMORY_URL)
        await a.initialise()
        assert await a.health_check() is True


class TestSQLiteAdapterHealthCheck:
    """health_check() verifies DB connectivity."""

    async def test_returns_true_for_valid_database(self, adapter: SQLiteMemoryAdapter) -> None:
        assert await adapter.health_check() is True

    async def test_returns_false_for_unreachable_database(self) -> None:
        # Use a path that requires permissions we don't have
        bad = SQLiteMemoryAdapter(database_url="sqlite+aiosqlite:////no/such/path/db.sqlite")
        result = await bad.health_check()
        assert result is False


class TestSQLiteAdapterSaveEntry:
    """save_entry() assigns an id and populates created_at."""

    async def test_returns_entry_with_positive_id(self, adapter: SQLiteMemoryAdapter) -> None:
        saved = await adapter.save_entry(_entry())
        assert saved.id > 0

    async def test_id_is_auto_incrementing(self, adapter: SQLiteMemoryAdapter) -> None:
        e1 = await adapter.save_entry(_entry(content="first"))
        e2 = await adapter.save_entry(_entry(content="second"))
        assert e2.id == e1.id + 1

    async def test_created_at_is_set_when_none(self, adapter: SQLiteMemoryAdapter) -> None:
        saved = await adapter.save_entry(_entry())
        assert saved.created_at is not None

    async def test_created_at_is_timezone_aware(self, adapter: SQLiteMemoryAdapter) -> None:
        saved = await adapter.save_entry(_entry())
        assert saved.created_at.tzinfo is not None

    async def test_explicit_created_at_is_preserved(self, adapter: SQLiteMemoryAdapter) -> None:
        ts = _dt(2025, 6, 15, 12)
        saved = await adapter.save_entry(_entry(created_at=ts))
        # Should match within a second (SQLite stores microseconds)
        assert abs((saved.created_at - ts).total_seconds()) < 1

    async def test_original_entry_is_not_mutated(self, adapter: SQLiteMemoryAdapter) -> None:
        original = _entry()
        assert original.id == 0
        await adapter.save_entry(original)
        assert original.id == 0  # original is unchanged; a new object is returned

    async def test_entry_appears_in_get_recent(self, adapter: SQLiteMemoryAdapter) -> None:
        await adapter.save_entry(_entry(content="remember this"))
        results = await adapter.get_recent_entries()
        assert any(e.content == "remember this" for e in results)


class TestSQLiteAdapterSaveEntryFields:
    """All MemoryEntry fields round-trip through the database correctly."""

    async def test_entry_type_preserved(self, adapter: SQLiteMemoryAdapter) -> None:
        saved = await adapter.save_entry(_entry(entry_type="tool_result"))
        assert saved.entry_type == "tool_result"

    async def test_content_preserved(self, adapter: SQLiteMemoryAdapter) -> None:
        saved = await adapter.save_entry(_entry(content="exact content"))
        assert saved.content == "exact content"

    async def test_source_preserved(self, adapter: SQLiteMemoryAdapter) -> None:
        saved = await adapter.save_entry(_entry(source="orchestrator"))
        assert saved.source == "orchestrator"

    async def test_correlation_id_preserved(self, adapter: SQLiteMemoryAdapter) -> None:
        saved = await adapter.save_entry(
            MemoryEntry(entry_type="fact", content="x", correlation_id="corr-abc-123")
        )
        assert saved.correlation_id == "corr-abc-123"

    async def test_metadata_dict_preserved(self, adapter: SQLiteMemoryAdapter) -> None:
        meta = {"tool": "calculator", "expression": "6*7", "result": 42}
        saved = await adapter.save_entry(_entry(metadata=meta))
        assert saved.metadata["tool"] == "calculator"
        assert saved.metadata["result"] == 42

    async def test_session_id_preserved(self, adapter: SQLiteMemoryAdapter) -> None:
        # First save a session so the FK is valid
        sess = await adapter.save_session(_session())
        saved = await adapter.save_entry(_entry(session_id=sess.id))
        assert saved.session_id == sess.id

    async def test_session_id_none_preserved(self, adapter: SQLiteMemoryAdapter) -> None:
        saved = await adapter.save_entry(_entry())
        assert saved.session_id is None

    async def test_empty_source_preserved(self, adapter: SQLiteMemoryAdapter) -> None:
        saved = await adapter.save_entry(MemoryEntry(entry_type="fact", content="x"))
        assert saved.source == ""

    async def test_empty_correlation_id_preserved(self, adapter: SQLiteMemoryAdapter) -> None:
        saved = await adapter.save_entry(MemoryEntry(entry_type="fact", content="x"))
        assert saved.correlation_id == ""

    async def test_empty_metadata_preserved(self, adapter: SQLiteMemoryAdapter) -> None:
        saved = await adapter.save_entry(MemoryEntry(entry_type="fact", content="x"))
        assert saved.metadata == {}


class TestSQLiteAdapterSaveSession:
    """save_session() INSERT and UPDATE paths."""

    async def test_new_session_gets_positive_id(self, adapter: SQLiteMemoryAdapter) -> None:
        saved = await adapter.save_session(_session())
        assert saved.id > 0

    async def test_new_session_ids_are_unique(self, adapter: SQLiteMemoryAdapter) -> None:
        s1 = await adapter.save_session(_session())
        s2 = await adapter.save_session(_session())
        assert s1.id != s2.id

    async def test_user_name_preserved(self, adapter: SQLiteMemoryAdapter) -> None:
        saved = await adapter.save_session(_session(user_name="Subbu"))
        assert saved.user_name == "Subbu"

    async def test_started_at_preserved(self, adapter: SQLiteMemoryAdapter) -> None:
        ts = _dt(2025, 4, 1, 9)
        saved = await adapter.save_session(_session(started_at=ts))
        assert abs((saved.started_at - ts).total_seconds()) < 1

    async def test_ended_at_none_on_open_session(self, adapter: SQLiteMemoryAdapter) -> None:
        saved = await adapter.save_session(_session())
        assert saved.ended_at is None
        assert saved.is_active is True

    async def test_update_sets_ended_at(self, adapter: SQLiteMemoryAdapter) -> None:
        saved = await adapter.save_session(_session(started_at=_dt(hour=9)))
        end_ts = _dt(hour=10)
        saved.ended_at = end_ts
        saved.turn_count = 7
        updated = await adapter.save_session(saved)
        assert updated.ended_at is not None
        assert updated.turn_count == 7
        assert updated.is_active is False

    async def test_update_preserves_id(self, adapter: SQLiteMemoryAdapter) -> None:
        saved = await adapter.save_session(_session())
        original_id = saved.id
        saved.ended_at = _dt(hour=1)
        updated = await adapter.save_session(saved)
        assert updated.id == original_id

    async def test_update_unknown_id_raises(self, adapter: SQLiteMemoryAdapter) -> None:
        ghost = SessionRecord(started_at=_dt(), user_name="Subbu", id=9999)
        with pytest.raises(RuntimeError, match="not found"):
            await adapter.save_session(ghost)

    async def test_session_appears_in_history(self, adapter: SQLiteMemoryAdapter) -> None:
        await adapter.save_session(_session())
        history = await adapter.get_session_history()
        assert len(history) == 1

    async def test_notes_preserved_on_update(self, adapter: SQLiteMemoryAdapter) -> None:
        saved = await adapter.save_session(_session())
        saved.notes = "Good session."
        saved.ended_at = _dt(hour=1)
        updated = await adapter.save_session(saved)
        assert updated.notes == "Good session."


class TestSQLiteAdapterSaveSessionStudyDay:
    """save_session() records today in study_days when inserting."""

    async def test_study_streak_is_at_least_one_after_session_today(
        self, adapter: SQLiteMemoryAdapter
    ) -> None:
        # A session started "today" (use current real time so the streak logic
        # aligns with datetime.date.today())
        now = datetime.datetime.now(datetime.timezone.utc)
        await adapter.save_session(_session(started_at=now))
        streak = await adapter.get_study_streak()
        assert streak >= 1

    async def test_second_session_same_day_does_not_duplicate_study_day(
        self, adapter: SQLiteMemoryAdapter
    ) -> None:
        now = datetime.datetime.now(datetime.timezone.utc)
        await adapter.save_session(_session(started_at=now))
        await adapter.save_session(_session(started_at=now))
        streak = await adapter.get_study_streak()
        # Streak should still be 1 (or more if previous days exist) — not doubled
        assert streak >= 1


class TestSQLiteAdapterGetRecentEntries:
    """get_recent_entries() ordering, limit, and type filter."""

    async def test_empty_when_no_entries(self, adapter: SQLiteMemoryAdapter) -> None:
        assert await adapter.get_recent_entries() == []

    async def test_respects_limit(self, adapter: SQLiteMemoryAdapter) -> None:
        for i in range(5):
            await adapter.save_entry(_entry(content=f"entry {i}"))
        results = await adapter.get_recent_entries(limit=3)
        assert len(results) == 3

    async def test_returns_newest_first(self, adapter: SQLiteMemoryAdapter) -> None:
        ts1 = _dt(hour=8)
        ts2 = _dt(hour=9)
        await adapter.save_entry(_entry(content="older", created_at=ts1))
        await adapter.save_entry(_entry(content="newer", created_at=ts2))
        results = await adapter.get_recent_entries()
        assert results[0].content == "newer"
        assert results[1].content == "older"

    async def test_filters_by_entry_type(self, adapter: SQLiteMemoryAdapter) -> None:
        await adapter.save_entry(_entry(entry_type="fact", content="a fact"))
        await adapter.save_entry(_entry(entry_type="note", content="a note"))
        await adapter.save_entry(_entry(entry_type="fact", content="another fact"))
        facts = await adapter.get_recent_entries(entry_type="fact")
        assert len(facts) == 2
        assert all(e.entry_type == "fact" for e in facts)

    async def test_type_filter_returns_empty_when_no_match(
        self, adapter: SQLiteMemoryAdapter
    ) -> None:
        await adapter.save_entry(_entry(entry_type="fact", content="a fact"))
        results = await adapter.get_recent_entries(entry_type="note")
        assert results == []

    async def test_no_filter_returns_all_types(self, adapter: SQLiteMemoryAdapter) -> None:
        await adapter.save_entry(_entry(entry_type="fact", content="f"))
        await adapter.save_entry(_entry(entry_type="note", content="n"))
        results = await adapter.get_recent_entries()
        assert len(results) == 2


class TestSQLiteAdapterSearchEntries:
    """search_entries() LIKE matching, case-insensitivity, empty query."""

    async def test_empty_query_returns_empty_list(self, adapter: SQLiteMemoryAdapter) -> None:
        await adapter.save_entry(_entry(content="hello world"))
        assert await adapter.search_entries("") == []

    async def test_whitespace_only_query_returns_empty(self, adapter: SQLiteMemoryAdapter) -> None:
        await adapter.save_entry(_entry(content="hello world"))
        assert await adapter.search_entries("   ") == []

    async def test_finds_exact_substring(self, adapter: SQLiteMemoryAdapter) -> None:
        await adapter.save_entry(_entry(content="PAIOS Phase 4 memory system"))
        results = await adapter.search_entries("Phase 4")
        assert len(results) == 1

    async def test_case_insensitive_match(self, adapter: SQLiteMemoryAdapter) -> None:
        await adapter.save_entry(_entry(content="PAIOS Phase 4"))
        results = await adapter.search_entries("phase 4")
        assert len(results) == 1

    async def test_no_match_returns_empty(self, adapter: SQLiteMemoryAdapter) -> None:
        await adapter.save_entry(_entry(content="hello"))
        results = await adapter.search_entries("xyz")
        assert results == []

    async def test_multiple_matches(self, adapter: SQLiteMemoryAdapter) -> None:
        await adapter.save_entry(_entry(content="calculator used for 2+2"))
        await adapter.save_entry(_entry(content="calculator used for 3*3"))
        await adapter.save_entry(_entry(content="file tool used"))
        results = await adapter.search_entries("calculator")
        assert len(results) == 2

    async def test_respects_limit(self, adapter: SQLiteMemoryAdapter) -> None:
        for i in range(5):
            await adapter.save_entry(_entry(content=f"match entry {i}"))
        results = await adapter.search_entries("match", limit=2)
        assert len(results) == 2

    async def test_returns_newest_first(self, adapter: SQLiteMemoryAdapter) -> None:
        await adapter.save_entry(_entry(content="older match", created_at=_dt(hour=8)))
        await adapter.save_entry(_entry(content="newer match", created_at=_dt(hour=9)))
        results = await adapter.search_entries("match")
        assert results[0].content == "newer match"


class TestSQLiteAdapterGetSessionHistory:
    """get_session_history() ordering and limit."""

    async def test_empty_when_no_sessions(self, adapter: SQLiteMemoryAdapter) -> None:
        assert await adapter.get_session_history() == []

    async def test_returns_newest_first(self, adapter: SQLiteMemoryAdapter) -> None:
        await adapter.save_session(_session(started_at=_dt(hour=8)))
        await adapter.save_session(_session(started_at=_dt(hour=9)))
        history = await adapter.get_session_history()
        assert history[0].started_at > history[1].started_at

    async def test_respects_limit(self, adapter: SQLiteMemoryAdapter) -> None:
        for i in range(5):
            await adapter.save_session(_session(started_at=_dt(hour=i)))
        history = await adapter.get_session_history(limit=2)
        assert len(history) == 2

    async def test_all_fields_present_in_result(self, adapter: SQLiteMemoryAdapter) -> None:
        ts = _dt(2025, 3, 10, 10)
        await adapter.save_session(
            SessionRecord(started_at=ts, user_name="Subbu", turn_count=3)
        )
        history = await adapter.get_session_history()
        assert history[0].user_name == "Subbu"
        assert history[0].turn_count == 3


class TestSQLiteAdapterGetStudyStreak:
    """get_study_streak() consecutive-day streak calculation."""

    async def test_returns_zero_with_no_sessions(self, adapter: SQLiteMemoryAdapter) -> None:
        assert await adapter.get_study_streak() == 0

    async def test_returns_zero_when_last_session_is_old(
        self, adapter: SQLiteMemoryAdapter
    ) -> None:
        # A session from 10 days ago — should not count as a streak
        old = datetime.datetime.now(_UTC) - datetime.timedelta(days=10)
        await adapter.save_session(_session(started_at=old))
        assert await adapter.get_study_streak() == 0

    async def test_returns_one_for_session_today(self, adapter: SQLiteMemoryAdapter) -> None:
        now = datetime.datetime.now(_UTC)
        await adapter.save_session(_session(started_at=now))
        streak = await adapter.get_study_streak()
        assert streak == 1

    async def test_returns_one_for_session_yesterday_only(
        self, adapter: SQLiteMemoryAdapter
    ) -> None:
        yesterday = datetime.datetime.now(_UTC) - datetime.timedelta(days=1)
        await adapter.save_session(_session(started_at=yesterday))
        streak = await adapter.get_study_streak()
        assert streak == 1

    async def test_returns_two_for_today_and_yesterday(
        self, adapter: SQLiteMemoryAdapter
    ) -> None:
        now = datetime.datetime.now(_UTC)
        yesterday = now - datetime.timedelta(days=1)
        await adapter.save_session(_session(started_at=now))
        await adapter.save_session(_session(started_at=yesterday))
        streak = await adapter.get_study_streak()
        assert streak == 2

    async def test_gap_resets_streak(self, adapter: SQLiteMemoryAdapter) -> None:
        # Today and 3 days ago — gap on day 1 and day 2 — streak = 1
        now = datetime.datetime.now(_UTC)
        three_days_ago = now - datetime.timedelta(days=3)
        await adapter.save_session(_session(started_at=now))
        await adapter.save_session(_session(started_at=three_days_ago))
        streak = await adapter.get_study_streak()
        assert streak == 1

    async def test_multiple_sessions_same_day_count_as_one(
        self, adapter: SQLiteMemoryAdapter
    ) -> None:
        # Use a fixed midday timestamp so +2h cannot cross midnight and
        # land on a different calendar day (would make this test flaky near UTC midnight).
        today = datetime.datetime.now(_UTC).date()
        noon = datetime.datetime(today.year, today.month, today.day, 12, 0, 0, tzinfo=_UTC)
        await adapter.save_session(_session(started_at=noon))
        await adapter.save_session(_session(started_at=noon + datetime.timedelta(hours=2)))
        streak = await adapter.get_study_streak()
        assert streak == 1  # same day, not 2

    async def test_three_consecutive_days(self, adapter: SQLiteMemoryAdapter) -> None:
        now = datetime.datetime.now(_UTC)
        for days_ago in range(3):
            ts = now - datetime.timedelta(days=days_ago)
            await adapter.save_session(_session(started_at=ts))
        streak = await adapter.get_study_streak()
        assert streak == 3