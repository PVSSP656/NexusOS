"""
adapters/memory/sqlite_memory.py — SQLite implementation of MemoryPort.

This is the ONLY file in the codebase that imports SQLAlchemy session
or engine types. All other code interacts with the MemoryPort abstract
interface (core/ports/memory.py).

Responsibilities:
    - Create the database schema on first use (create_all is idempotent).
    - Implement every MemoryPort method against the three ORM tables
      defined in adapters/memory/models.py.
    - Convert between SQLAlchemy Row objects and domain dataclasses
      (MemoryEntry, SessionRecord).
    - Ensure all datetime values are stored and returned as UTC-aware.
    - Implement streak calculation purely in Python after fetching the
      relevant date rows.

Architecture:
    SQLiteMemoryAdapter depends only on:
        - paios.core.ports.memory     (MemoryPort interface)
        - paios.core.domain.memory    (MemoryEntry, SessionRecord)
        - paios.adapters.memory.models (ORM table classes, Base)
        - paios.observability.logger   (structured logging)
        - sqlalchemy (async engine + session)
        - aiosqlite  (async SQLite driver — declared in pyproject.toml)

    No imports from agents/, orchestrator/, tools/, or cli/.

Design decisions:
    - Async engine + async_sessionmaker: each public method opens a
      session, does its work, and commits (or rolls back on error).
      Sessions are not shared between calls; there is no connection pool
      leak risk with SQLite.
    - _ensure_schema() is called once in __init__ via asyncio — but
      since __init__ cannot be async, the adapter exposes an explicit
      async initialise() method. The factory calls it before returning
      the adapter to the caller. Tests call it in their fixtures.
    - Datetime handling: all datetimes going INTO the DB are converted
      to UTC (timezone-aware). Datetimes coming OUT are given UTC tzinfo
      if they are naive (SQLite stores TEXT; aiosqlite returns naive
      datetime objects).
    - Streak algorithm: fetch all study_days.date rows for the last
      N days (capped at a reasonable window), sort descending, then
      walk the list counting consecutive days.
    - save_session() uses id == 0 as the "new record" signal: INSERT
      if id == 0, UPDATE otherwise. This matches the domain model
      convention established in SessionRecord.is_persisted.

Usage::

    adapter = SQLiteMemoryAdapter(database_url="sqlite+aiosqlite:///path/to/db")
    await adapter.initialise()   # creates tables if they don't exist

    entry = MemoryEntry(entry_type="conversation", content="Hello", source="cli")
    saved = await adapter.save_entry(entry)
    print(saved.id)   # > 0
"""

from __future__ import annotations

import datetime
import json
from typing import Any

from sqlalchemy import select, text
from sqlalchemy.dialects.sqlite import insert as sqlite_insert
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker, create_async_engine

from paios.adapters.memory.models import Base, MemoryEntryRow, SessionRow, StudyDayRow
from paios.core.domain.memory import MemoryEntry, SessionRecord
from paios.core.ports.memory import MemoryPort
from paios.observability.logger import get_logger

log = get_logger(__name__)

# Maximum number of study-day rows to fetch when computing the streak.
# 365 days is far more than any realistic streak; caps the query size.
_STREAK_WINDOW_DAYS = 365


def _utc_now() -> datetime.datetime:
    """Return the current UTC time as a timezone-aware datetime."""
    return datetime.datetime.now(datetime.timezone.utc)


def _ensure_utc(dt: datetime.datetime) -> datetime.datetime:
    """
    Return dt with UTC tzinfo attached.

    aiosqlite returns naive datetimes from DateTime columns. This helper
    attaches UTC so all domain objects consistently carry timezone info.
    If dt already has tzinfo, it is returned unchanged.
    """
    if dt.tzinfo is None:
        return dt.replace(tzinfo=datetime.timezone.utc)
    return dt


def _row_to_entry(row: MemoryEntryRow) -> MemoryEntry:
    """Convert a MemoryEntryRow ORM object to a MemoryEntry domain object."""
    return MemoryEntry(
        id=row.id,
        entry_type=row.entry_type,
        content=row.content,
        source=row.source or "",
        correlation_id=row.correlation_id or "",
        metadata=dict(row.metadata_json) if row.metadata_json else {},
        session_id=row.session_id,
        created_at=_ensure_utc(row.created_at),
    )


def _row_to_session(row: SessionRow) -> SessionRecord:
    """Convert a SessionRow ORM object to a SessionRecord domain object."""
    return SessionRecord(
        id=row.id,
        started_at=_ensure_utc(row.started_at),
        ended_at=_ensure_utc(row.ended_at) if row.ended_at is not None else None,
        turn_count=row.turn_count,
        user_name=row.user_name,
        notes=row.notes or "",
    )


class SQLiteMemoryAdapter(MemoryPort):
    """
    SQLite-backed implementation of the MemoryPort interface.

    Uses SQLAlchemy 2.0 async API with the aiosqlite driver so memory
    operations do not block the event loop. The database file is created
    automatically if it does not exist; schema tables are created on the
    first call to ``initialise()``.

    Dependency injection:
        Pass ``database_url`` at construction time. In production this
        comes from ``get_settings().paths.database_path`` (via the
        factory); in unit tests pass ``"sqlite+aiosqlite:///:memory:"``
        for a fresh in-memory database per test.
    """

    def __init__(self, database_url: str) -> None:
        """
        Args:
            database_url: SQLAlchemy async URL, e.g.
                ``"sqlite+aiosqlite:////absolute/path/to/paios.db"`` or
                ``"sqlite+aiosqlite:///:memory:"`` for in-memory tests.
        """
        self._database_url = database_url
        self._engine = create_async_engine(
            database_url,
            echo=False,           # Set True temporarily for SQL debugging
            future=True,
        )
        self._session_factory: async_sessionmaker[AsyncSession] = async_sessionmaker(
            bind=self._engine,
            expire_on_commit=False,
            class_=AsyncSession,
        )
        self._initialised = False
        log.info("sqlite_memory_adapter_created", url=database_url)

    # ── Lifecycle ─────────────────────────────────────────────────────────

    async def initialise(self) -> None:
        """
        Create all database tables if they do not already exist.

        Idempotent — safe to call multiple times. Must be called once
        before any other method. The factory calls this automatically;
        tests call it in their async fixtures.
        """
        async with self._engine.begin() as conn:
            await conn.run_sync(Base.metadata.create_all)
        self._initialised = True
        log.info("sqlite_memory_schema_ready", url=self._database_url)

    # ── MemoryPort: write operations ──────────────────────────────────────

    async def save_entry(self, entry: MemoryEntry) -> MemoryEntry:
        """
        INSERT a new MemoryEntry row and return it with id + created_at set.

        If ``entry.created_at`` is None, the current UTC time is used.
        """
        created_at = entry.created_at if entry.created_at is not None else _utc_now()

        row = MemoryEntryRow(
            entry_type=entry.entry_type,
            content=entry.content,
            source=entry.source,
            correlation_id=entry.correlation_id,
            metadata_json=entry.metadata,
            session_id=entry.session_id,
            created_at=created_at,
        )

        async with self._session_factory() as session:
            async with session.begin():
                session.add(row)
            # After commit, row.id is populated by SQLAlchemy
            await session.refresh(row)

        log.debug(
            "memory_entry_saved",
            id=row.id,
            entry_type=entry.entry_type,
            source=entry.source,
        )
        return _row_to_entry(row)

    async def save_session(self, record: SessionRecord) -> SessionRecord:
        """
        INSERT or UPDATE a SessionRecord.

        If ``record.id == 0``: INSERT a new row.
        If ``record.id > 0``:  UPDATE the existing row (e.g. to set ended_at).

        Also records today in study_days on INSERT (new session = activity today).
        """
        async with self._session_factory() as session:
            async with session.begin():
                if not record.is_persisted:
                    # New session — INSERT
                    row = SessionRow(
                        started_at=record.started_at,
                        ended_at=record.ended_at,
                        turn_count=record.turn_count,
                        user_name=record.user_name,
                        notes=record.notes,
                    )
                    session.add(row)
                    await session.flush()  # populates row.id before commit

                    # Record activity for today in study_days
                    today = record.started_at.date()
                    await self._record_study_day(session, today)
                else:
                    # Existing session — UPDATE
                    row = await session.get(SessionRow, record.id)
                    if row is None:
                        raise RuntimeError(
                            f"SessionRecord id={record.id} not found in database."
                        )
                    row.ended_at = record.ended_at
                    row.turn_count = record.turn_count
                    row.notes = record.notes

            await session.refresh(row)

        log.debug(
            "session_record_saved",
            id=row.id,
            user=record.user_name,
            turns=record.turn_count,
            active=record.is_active,
        )
        return _row_to_session(row)

    # ── MemoryPort: read operations ───────────────────────────────────────

    async def get_recent_entries(
        self,
        limit: int = 20,
        entry_type: str | None = None,
    ) -> list[MemoryEntry]:
        """
        Return up to ``limit`` entries, newest first.

        Optionally filtered by ``entry_type``.
        """
        async with self._session_factory() as session:
            stmt = select(MemoryEntryRow).order_by(
                MemoryEntryRow.created_at.desc()
            )
            if entry_type is not None:
                stmt = stmt.where(MemoryEntryRow.entry_type == entry_type)
            stmt = stmt.limit(limit)

            result = await session.execute(stmt)
            rows = result.scalars().all()

        return [_row_to_entry(r) for r in rows]

    async def search_entries(
        self,
        query: str,
        limit: int = 10,
    ) -> list[MemoryEntry]:
        """
        Return entries whose content contains ``query`` (case-insensitive LIKE).

        Returns an empty list if ``query`` is blank.
        """
        stripped = query.strip()
        if not stripped:
            return []

        pattern = f"%{stripped}%"

        async with self._session_factory() as session:
            stmt = (
                select(MemoryEntryRow)
                .where(MemoryEntryRow.content.ilike(pattern))
                .order_by(MemoryEntryRow.created_at.desc())
                .limit(limit)
            )
            result = await session.execute(stmt)
            rows = result.scalars().all()

        return [_row_to_entry(r) for r in rows]

    async def get_session_history(
        self,
        limit: int = 50,
    ) -> list[SessionRecord]:
        """
        Return up to ``limit`` sessions, newest first.
        """
        async with self._session_factory() as session:
            stmt = (
                select(SessionRow)
                .order_by(SessionRow.started_at.desc())
                .limit(limit)
            )
            result = await session.execute(stmt)
            rows = result.scalars().all()

        return [_row_to_session(r) for r in rows]

    async def get_study_streak(self) -> int:
        """
        Return the current consecutive-day study streak.

        Fetches study_days rows for the past ``_STREAK_WINDOW_DAYS`` days,
        sorts them descending, and counts the unbroken chain ending today
        or yesterday.

        Returns 0 if there is no activity today or yesterday.
        """
        today = datetime.date.today()
        window_start = today - datetime.timedelta(days=_STREAK_WINDOW_DAYS)

        async with self._session_factory() as session:
            stmt = (
                select(StudyDayRow.date)
                .where(StudyDayRow.date >= window_start)
                .order_by(StudyDayRow.date.desc())
            )
            result = await session.execute(stmt)
            dates: list[datetime.date] = list(result.scalars().all())

        if not dates:
            return 0

        # The streak must start from today or yesterday; otherwise it's broken.
        most_recent = dates[0]
        if most_recent < today - datetime.timedelta(days=1):
            return 0

        # Walk the sorted list counting consecutive days.
        streak = 1
        for i in range(1, len(dates)):
            expected = dates[i - 1] - datetime.timedelta(days=1)
            if dates[i] == expected:
                streak += 1
            else:
                break

        return streak

    # ── MemoryPort: infrastructure ────────────────────────────────────────

    async def health_check(self) -> bool:
        """
        Execute a trivial SQL query to verify the database is reachable.

        Returns True on success, False on any exception.
        """
        try:
            async with self._session_factory() as session:
                await session.execute(text("SELECT 1"))
            return True
        except Exception as exc:  # noqa: BLE001
            log.warning("memory_health_check_failed", error=str(exc))
            return False

    # ── Private helpers ───────────────────────────────────────────────────

    @staticmethod
    async def _record_study_day(
        session: AsyncSession,
        date: datetime.date,
    ) -> None:
        """
        Upsert a study_days row for ``date``.

        Uses SQLite's INSERT OR IGNORE dialect so duplicate dates are
        silently skipped. If the row already exists, activity_count is
        incremented via a separate UPDATE.

        Must be called inside an active transaction (session.begin()).
        """
        now = _utc_now()

        # INSERT OR IGNORE the date (no-op if it exists)
        insert_stmt = sqlite_insert(StudyDayRow).values(
            date=date,
            activity_count=1,
            created_at=now,
        ).prefix_with("OR IGNORE")
        await session.execute(insert_stmt)

        # INCREMENT activity_count regardless (covers the existing-row case)
        update_stmt = text(
            "UPDATE study_days SET activity_count = activity_count + 1 "
            "WHERE date = :date"
        )
        await session.execute(update_stmt, {"date": date.isoformat()})
