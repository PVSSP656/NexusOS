"""
adapters/memory/models.py — SQLAlchemy ORM table definitions.

These are the database-layer representations of the memory domain models.
They are kept strictly separate from the domain dataclasses in
core/domain/memory.py so that SQLAlchemy types never leak into the core.

Tables defined here:
    memory_entries — persisted MemoryEntry rows
    sessions       — persisted SessionRecord rows
    study_days     — one row per calendar day; drives streak calculation

Design decisions:
    - Uses SQLAlchemy 2.0 mapped_column / DeclarativeBase style.
      This is the modern API and matches the sqlalchemy>=2.0.30
      dependency already declared in pyproject.toml.
    - All datetime columns store UTC; the adapter is responsible for
      ensuring datetimes are timezone-aware before INSERT and for
      attaching UTC after SELECT.
    - metadata_json stores MemoryEntry.metadata as a JSON string.
      SQLAlchemy's JSON column type handles serialisation transparently
      with SQLite (stored as TEXT, round-trips via json.loads/dumps).
    - study_days.date is a DATE column with a UNIQUE constraint — only
      one row per calendar day. The adapter uses INSERT OR IGNORE to
      record activity without failing on duplicates.
    - No relationship() declarations: the adapter performs explicit
      joins where needed rather than lazy-loading, which would be
      invisible and potentially slow.
    - Base is exported so SQLiteMemoryAdapter can call
      Base.metadata.create_all(engine) on startup.

No business logic lives here. All query logic belongs in
adapters/memory/sqlite_memory.py.
"""

from __future__ import annotations

import datetime

from sqlalchemy import DATE, JSON, DateTime, ForeignKey, Index, Integer, String, Text
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column


class Base(DeclarativeBase):
    """Shared declarative base for all PAIOS memory ORM models."""


# ── memory_entries ────────────────────────────────────────────────────────────

class MemoryEntryRow(Base):
    """
    ORM mapping for the ``memory_entries`` table.

    Each row represents one MemoryEntry domain object. The adapter
    converts between MemoryEntryRow and MemoryEntry; nothing outside
    adapters/memory/ should import or instantiate this class.

    Columns:
        id             Primary key, auto-assigned by SQLite.
        entry_type     Categorical label ("conversation", "tool_result", …).
        content        The full text content of the memory.
        source         Producer identifier ("cli", "orchestrator", …).
        correlation_id Optional link to the structured log correlation ID.
        metadata_json  JSON blob for type-specific extra fields.
        session_id     FK to sessions.id; nullable.
        created_at     UTC insert timestamp, defaulted by the DB.
    """

    __tablename__ = "memory_entries"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    entry_type: Mapped[str] = mapped_column(String(64), nullable=False)
    content: Mapped[str] = mapped_column(Text, nullable=False)
    source: Mapped[str] = mapped_column(String(128), nullable=False, default="")
    correlation_id: Mapped[str] = mapped_column(String(64), nullable=False, default="")
    metadata_json: Mapped[dict] = mapped_column(JSON, nullable=False, default=dict)
    session_id: Mapped[int | None] = mapped_column(
        Integer, ForeignKey("sessions.id", ondelete="SET NULL"), nullable=True
    )
    created_at: Mapped[datetime.datetime] = mapped_column(
        DateTime(timezone=True), nullable=False
    )

    # ── Indexes ───────────────────────────────────────────────────────────

    __table_args__ = (
        Index("ix_memory_entries_entry_type", "entry_type"),
        Index("ix_memory_entries_session_id", "session_id"),
        Index("ix_memory_entries_created_at", "created_at"),
    )

    def __repr__(self) -> str:
        return (
            f"MemoryEntryRow(id={self.id}, type={self.entry_type!r}, "
            f"source={self.source!r})"
        )


# ── sessions ──────────────────────────────────────────────────────────────────

class SessionRow(Base):
    """
    ORM mapping for the ``sessions`` table.

    Each row represents one SessionRecord domain object. Sessions are
    opened at CLI startup and updated (with ended_at + final turn_count)
    at CLI exit.

    Columns:
        id          Primary key, auto-assigned by SQLite.
        started_at  UTC datetime when the session began.
        ended_at    UTC datetime when the session closed; NULL = active.
        turn_count  Number of complete user→assistant exchanges.
        user_name   User identifier from AppSettings.
        notes       Optional free-text end-of-session summary.
    """

    __tablename__ = "sessions"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    started_at: Mapped[datetime.datetime] = mapped_column(
        DateTime(timezone=True), nullable=False
    )
    ended_at: Mapped[datetime.datetime | None] = mapped_column(
        DateTime(timezone=True), nullable=True
    )
    turn_count: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    user_name: Mapped[str] = mapped_column(String(128), nullable=False)
    notes: Mapped[str] = mapped_column(Text, nullable=False, default="")

    # ── Indexes ───────────────────────────────────────────────────────────

    __table_args__ = (
        Index("ix_sessions_started_at", "started_at"),
        Index("ix_sessions_user_name", "user_name"),
    )

    def __repr__(self) -> str:
        active = self.ended_at is None
        return (
            f"SessionRow(id={self.id}, user={self.user_name!r}, "
            f"turns={self.turn_count}, active={active})"
        )


# ── study_days ────────────────────────────────────────────────────────────────

class StudyDayRow(Base):
    """
    ORM mapping for the ``study_days`` table.

    One row per calendar day on which the user was active. The streak
    algorithm walks backward from today counting consecutive rows.

    The UNIQUE constraint on ``date`` means the adapter can use
    INSERT OR IGNORE (via ``insert(...).prefix_with("OR IGNORE")``)
    to record activity for today without failing if a row already exists.

    Columns:
        id              Primary key.
        date            The calendar date (UTC). UNIQUE — one row per day.
        activity_count  Incremented each time a session starts on this day.
        created_at      When this day was first recorded.
    """

    __tablename__ = "study_days"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    date: Mapped[datetime.date] = mapped_column(DATE, nullable=False, unique=True)
    activity_count: Mapped[int] = mapped_column(Integer, nullable=False, default=1)
    created_at: Mapped[datetime.datetime] = mapped_column(
        DateTime(timezone=True), nullable=False
    )

    # ── Index ─────────────────────────────────────────────────────────────

    __table_args__ = (Index("ix_study_days_date", "date"),)

    def __repr__(self) -> str:
        return f"StudyDayRow(id={self.id}, date={self.date!r}, activity={self.activity_count})"
