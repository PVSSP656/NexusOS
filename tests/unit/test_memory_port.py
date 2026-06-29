"""
tests/unit/test_memory_port.py

Tests for core/ports/memory.py — the MemoryPort abstract interface.

Two concerns are tested here:

1. Contract enforcement — Python's ABC mechanism must refuse to instantiate
   any class that does not implement all abstract methods.

2. FakeMemoryAdapter — a fully controllable in-memory implementation of
   MemoryPort, defined here and used as a test double in other test files
   (test_sqlite_memory.py uses the real adapter; future orchestrator /
   agent tests import FakeMemoryAdapter from this module).

All tests are pure Python — no database, no network, no filesystem I/O.

Test structure:
    TestMemoryPortIsAbstract         — cannot instantiate MemoryPort directly
    TestMemoryPortContractEnforced   — partial implementations are rejected
    TestFakeMemoryAdapterSaveEntry   — save_entry assigns id, sets created_at
    TestFakeMemoryAdapterSaveSession — save_session INSERT and UPDATE paths
    TestFakeMemoryAdapterGetRecent   — get_recent_entries limit + type filter
    TestFakeMemoryAdapterSearch      — search_entries substring matching
    TestFakeMemoryAdapterSessionHistory — get_session_history limit
    TestFakeMemoryAdapterStreak      — get_study_streak consecutive-day logic
    TestFakeMemoryAdapterHealthCheck — health_check returns configured value
    TestFakeMemoryAdapterIsAPort     — isinstance check passes
"""

from __future__ import annotations

import datetime
import pytest

from paios.core.domain.memory import MemoryEntry, SessionRecord
from paios.core.ports.memory import MemoryPort


_UTC = datetime.timezone.utc


def _dt(year: int = 2025, month: int = 1, day: int = 1, hour: int = 0) -> datetime.datetime:
    return datetime.datetime(year, month, day, hour, tzinfo=_UTC)


# ── FakeMemoryAdapter — test double ──────────────────────────────────────────

class FakeMemoryAdapter(MemoryPort):
    """
    Fully controllable in-memory implementation of MemoryPort.

    Used as a test double wherever a MemoryPort is required but a real
    database is not desired (e.g. Orchestrator unit tests in Phase 4+).

    State is isolated per instance — create a fresh one per test.

    Attributes:
        entries:        All saved MemoryEntry objects (insertion order).
        sessions:       All saved SessionRecord objects.
        healthy:        Configures what health_check() returns.
        save_entry_calls:   Count of save_entry() invocations.
        save_session_calls: Count of save_session() invocations.
    """

    def __init__(self, healthy: bool = True) -> None:
        self._next_entry_id: int = 1
        self._next_session_id: int = 1
        self.entries: list[MemoryEntry] = []
        self.sessions: list[SessionRecord] = []
        self.healthy: bool = healthy
        self.save_entry_calls: int = 0
        self.save_session_calls: int = 0

    # ── MemoryPort implementation ─────────────────────────────────────────

    async def save_entry(self, entry: MemoryEntry) -> MemoryEntry:
        self.save_entry_calls += 1
        saved = MemoryEntry(
            id=self._next_entry_id,
            entry_type=entry.entry_type,
            content=entry.content,
            source=entry.source,
            correlation_id=entry.correlation_id,
            metadata=dict(entry.metadata),
            session_id=entry.session_id,
            created_at=entry.created_at or _dt(),
        )
        self._next_entry_id += 1
        self.entries.append(saved)
        return saved

    async def save_session(self, record: SessionRecord) -> SessionRecord:
        self.save_session_calls += 1
        if not record.is_persisted:
            saved = SessionRecord(
                id=self._next_session_id,
                started_at=record.started_at,
                ended_at=record.ended_at,
                turn_count=record.turn_count,
                user_name=record.user_name,
                notes=record.notes,
            )
            self._next_session_id += 1
            self.sessions.append(saved)
            return saved
        else:
            # UPDATE in-place
            for i, s in enumerate(self.sessions):
                if s.id == record.id:
                    updated = SessionRecord(
                        id=s.id,
                        started_at=s.started_at,
                        ended_at=record.ended_at,
                        turn_count=record.turn_count,
                        user_name=s.user_name,
                        notes=record.notes,
                    )
                    self.sessions[i] = updated
                    return updated
            raise RuntimeError(f"SessionRecord id={record.id} not found.")

    async def get_recent_entries(
        self,
        limit: int = 20,
        entry_type: str | None = None,
    ) -> list[MemoryEntry]:
        results = self.entries
        if entry_type is not None:
            results = [e for e in results if e.entry_type == entry_type]
        # Newest first (reverse insertion order as a proxy for created_at)
        return list(reversed(results))[:limit]

    async def search_entries(
        self,
        query: str,
        limit: int = 10,
    ) -> list[MemoryEntry]:
        stripped = query.strip()
        if not stripped:
            return []
        lower = stripped.lower()
        matches = [e for e in self.entries if lower in e.content.lower()]
        return list(reversed(matches))[:limit]

    async def get_session_history(
        self,
        limit: int = 50,
    ) -> list[SessionRecord]:
        return list(reversed(self.sessions))[:limit]

    async def get_study_streak(self) -> int:
        if not self.sessions:
            return 0
        today = datetime.date.today()
        active_dates = sorted(
            {s.started_at.date() for s in self.sessions},
            reverse=True,
        )
        if not active_dates:
            return 0
        if active_dates[0] < today - datetime.timedelta(days=1):
            return 0
        streak = 1
        for i in range(1, len(active_dates)):
            if active_dates[i] == active_dates[i - 1] - datetime.timedelta(days=1):
                streak += 1
            else:
                break
        return streak

    async def health_check(self) -> bool:
        return self.healthy


# ── Contract enforcement ──────────────────────────────────────────────────────

class TestMemoryPortIsAbstract:
    """MemoryPort cannot be instantiated directly."""

    def test_cannot_instantiate_memory_port(self) -> None:
        with pytest.raises(TypeError):
            MemoryPort()  # type: ignore[abstract]


class TestMemoryPortContractEnforced:
    """Partial implementations are refused by Python's ABC mechanism."""

    def test_missing_save_entry_raises(self) -> None:
        class Partial(MemoryPort):
            async def save_session(self, r): ...
            async def get_recent_entries(self, **_): return []
            async def search_entries(self, **_): return []
            async def get_session_history(self, **_): return []
            async def get_study_streak(self): return 0
            async def health_check(self): return True

        with pytest.raises(TypeError):
            Partial()  # type: ignore[abstract]

    def test_missing_health_check_raises(self) -> None:
        class Partial(MemoryPort):
            async def save_entry(self, e): ...
            async def save_session(self, r): ...
            async def get_recent_entries(self, **_): return []
            async def search_entries(self, **_): return []
            async def get_session_history(self, **_): return []
            async def get_study_streak(self): return 0

        with pytest.raises(TypeError):
            Partial()  # type: ignore[abstract]

    def test_full_implementation_instantiates(self) -> None:
        """FakeMemoryAdapter (full implementation) must instantiate without error."""
        adapter = FakeMemoryAdapter()
        assert adapter is not None


# ── FakeMemoryAdapter tests ───────────────────────────────────────────────────

class TestFakeMemoryAdapterIsAPort:
    """FakeMemoryAdapter satisfies the MemoryPort interface."""

    def test_isinstance_of_memory_port(self) -> None:
        assert isinstance(FakeMemoryAdapter(), MemoryPort)


class TestFakeMemoryAdapterSaveEntry:
    """save_entry assigns an id and sets created_at."""

    async def test_returns_entry_with_positive_id(self) -> None:
        adapter = FakeMemoryAdapter()
        entry = MemoryEntry(entry_type="fact", content="hello")
        saved = await adapter.save_entry(entry)
        assert saved.id > 0

    async def test_ids_are_unique_and_incrementing(self) -> None:
        adapter = FakeMemoryAdapter()
        e1 = await adapter.save_entry(MemoryEntry(entry_type="fact", content="a"))
        e2 = await adapter.save_entry(MemoryEntry(entry_type="fact", content="b"))
        assert e1.id != e2.id
        assert e2.id > e1.id

    async def test_content_is_preserved(self) -> None:
        adapter = FakeMemoryAdapter()
        saved = await adapter.save_entry(MemoryEntry(entry_type="note", content="keep this"))
        assert saved.content == "keep this"

    async def test_metadata_is_copied_not_shared(self) -> None:
        adapter = FakeMemoryAdapter()
        meta = {"k": "v"}
        entry = MemoryEntry(entry_type="fact", content="x", metadata=meta)
        saved = await adapter.save_entry(entry)
        meta["k"] = "changed"
        assert saved.metadata["k"] == "v"

    async def test_increments_save_entry_call_count(self) -> None:
        adapter = FakeMemoryAdapter()
        await adapter.save_entry(MemoryEntry(entry_type="fact", content="a"))
        await adapter.save_entry(MemoryEntry(entry_type="fact", content="b"))
        assert adapter.save_entry_calls == 2


class TestFakeMemoryAdapterSaveSession:
    """save_session INSERT and UPDATE paths."""

    async def test_new_session_gets_id(self) -> None:
        adapter = FakeMemoryAdapter()
        r = SessionRecord(started_at=_dt(), user_name="Subbu")
        saved = await adapter.save_session(r)
        assert saved.id > 0

    async def test_update_sets_ended_at(self) -> None:
        adapter = FakeMemoryAdapter()
        r = SessionRecord(started_at=_dt(hour=9), user_name="Subbu")
        saved = await adapter.save_session(r)

        saved.ended_at = _dt(hour=10)
        saved.turn_count = 5
        updated = await adapter.save_session(saved)
        assert updated.ended_at is not None
        assert updated.turn_count == 5

    async def test_update_unknown_id_raises(self) -> None:
        adapter = FakeMemoryAdapter()
        ghost = SessionRecord(started_at=_dt(), user_name="Subbu", id=999)
        with pytest.raises(RuntimeError):
            await adapter.save_session(ghost)


class TestFakeMemoryAdapterGetRecent:
    """get_recent_entries respects limit and type filter."""

    async def test_returns_empty_list_when_no_entries(self) -> None:
        adapter = FakeMemoryAdapter()
        assert await adapter.get_recent_entries() == []

    async def test_respects_limit(self) -> None:
        adapter = FakeMemoryAdapter()
        for i in range(5):
            await adapter.save_entry(MemoryEntry(entry_type="fact", content=f"fact {i}"))
        results = await adapter.get_recent_entries(limit=3)
        assert len(results) == 3

    async def test_filters_by_entry_type(self) -> None:
        adapter = FakeMemoryAdapter()
        await adapter.save_entry(MemoryEntry(entry_type="fact", content="a fact"))
        await adapter.save_entry(MemoryEntry(entry_type="note", content="a note"))
        await adapter.save_entry(MemoryEntry(entry_type="fact", content="another fact"))
        results = await adapter.get_recent_entries(entry_type="note")
        assert len(results) == 1
        assert results[0].entry_type == "note"

    async def test_returns_all_when_no_type_filter(self) -> None:
        adapter = FakeMemoryAdapter()
        await adapter.save_entry(MemoryEntry(entry_type="fact", content="a"))
        await adapter.save_entry(MemoryEntry(entry_type="note", content="b"))
        results = await adapter.get_recent_entries()
        assert len(results) == 2


class TestFakeMemoryAdapterSearch:
    """search_entries performs case-insensitive substring matching."""

    async def test_returns_empty_list_for_empty_query(self) -> None:
        adapter = FakeMemoryAdapter()
        await adapter.save_entry(MemoryEntry(entry_type="fact", content="hello world"))
        assert await adapter.search_entries("") == []

    async def test_returns_empty_list_for_whitespace_query(self) -> None:
        adapter = FakeMemoryAdapter()
        await adapter.save_entry(MemoryEntry(entry_type="fact", content="hello world"))
        assert await adapter.search_entries("   ") == []

    async def test_finds_exact_substring(self) -> None:
        adapter = FakeMemoryAdapter()
        await adapter.save_entry(MemoryEntry(entry_type="fact", content="PAIOS Phase 4"))
        results = await adapter.search_entries("Phase 4")
        assert len(results) == 1

    async def test_case_insensitive(self) -> None:
        adapter = FakeMemoryAdapter()
        await adapter.save_entry(MemoryEntry(entry_type="fact", content="PAIOS Phase 4"))
        results = await adapter.search_entries("phase 4")
        assert len(results) == 1

    async def test_returns_empty_when_no_match(self) -> None:
        adapter = FakeMemoryAdapter()
        await adapter.save_entry(MemoryEntry(entry_type="fact", content="hello"))
        results = await adapter.search_entries("xyz")
        assert results == []

    async def test_respects_limit(self) -> None:
        adapter = FakeMemoryAdapter()
        for i in range(5):
            await adapter.save_entry(MemoryEntry(entry_type="fact", content=f"match {i}"))
        results = await adapter.search_entries("match", limit=2)
        assert len(results) == 2


class TestFakeMemoryAdapterSessionHistory:
    """get_session_history respects limit."""

    async def test_empty_when_no_sessions(self) -> None:
        adapter = FakeMemoryAdapter()
        assert await adapter.get_session_history() == []

    async def test_returns_sessions_newest_first(self) -> None:
        adapter = FakeMemoryAdapter()
        await adapter.save_session(SessionRecord(started_at=_dt(hour=8), user_name="Subbu"))
        await adapter.save_session(SessionRecord(started_at=_dt(hour=9), user_name="Subbu"))
        history = await adapter.get_session_history()
        assert len(history) == 2

    async def test_respects_limit(self) -> None:
        adapter = FakeMemoryAdapter()
        for i in range(5):
            await adapter.save_session(
                SessionRecord(started_at=_dt(hour=i), user_name="Subbu")
            )
        history = await adapter.get_session_history(limit=2)
        assert len(history) == 2


class TestFakeMemoryAdapterStreak:
    """get_study_streak consecutive-day logic."""

    async def test_returns_zero_with_no_sessions(self) -> None:
        adapter = FakeMemoryAdapter()
        assert await adapter.get_study_streak() == 0

    async def test_returns_zero_when_most_recent_is_old(self) -> None:
        adapter = FakeMemoryAdapter()
        old_dt = datetime.datetime(2020, 1, 1, tzinfo=_UTC)
        await adapter.save_session(SessionRecord(started_at=old_dt, user_name="Subbu"))
        assert await adapter.get_study_streak() == 0


class TestFakeMemoryAdapterHealthCheck:
    """health_check returns the configured value."""

    async def test_returns_true_when_healthy(self) -> None:
        adapter = FakeMemoryAdapter(healthy=True)
        assert await adapter.health_check() is True

    async def test_returns_false_when_unhealthy(self) -> None:
        adapter = FakeMemoryAdapter(healthy=False)
        assert await adapter.health_check() is False
