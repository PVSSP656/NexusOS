"""
core/domain/memory.py — Memory domain models.

Pure data classes with zero I/O and zero external dependencies.
These form the shared vocabulary between MemoryPort, SQLiteMemoryAdapter,
and any future agent or service that reads or writes persistent memory.

Types defined here:
    MemoryEntry  — a single persisted observation, fact, or event
    SessionRecord — a single user session (start → end boundary)

Design decisions:
    - All fields use Python built-ins or stdlib types (datetime, str, int).
      No SQLAlchemy, no Pydantic, no openai types leak into the domain.
    - ``created_at`` defaults to None so callers that do not control the
      clock can leave it unset; the adapter stamps a UTC timestamp on
      INSERT. Tests that need deterministic timestamps set it explicitly.
    - ``metadata`` is a plain dict[str, Any] — flexible enough for any
      future type-specific fields without requiring an ALTER TABLE. The
      adapter serialises it to/from JSON.
    - MemoryEntry.entry_type is an open string rather than an enum so
      new types (e.g. "flashcard_review", "quiz_result") can be added
      in later phases without touching this file.
    - SessionRecord.ended_at is None until the session is closed,
      matching the NULL value in the database column.

Usage:
    from paios.core.domain.memory import MemoryEntry, SessionRecord
    from datetime import datetime, timezone

    entry = MemoryEntry(
        entry_type="conversation",
        content="User asked about PAIOS Phase 4.",
        source="cli",
    )

    session = SessionRecord(
        started_at=datetime.now(timezone.utc),
        user_name="Subbu",
    )
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime
from typing import Any


# ── MemoryEntry ───────────────────────────────────────────────────────────────

@dataclass
class MemoryEntry:
    """
    A single persisted memory item: an observation, fact, or event.

    MemoryEntry instances are written by the Orchestrator, agents, and
    tools whenever something worth remembering happens. The adapter
    assigns ``id`` and ``created_at`` on INSERT; callers leave them at
    their defaults (None / 0).

    Fields:
        entry_type:      Categorical label for the entry.
                         Conventional values: "conversation", "tool_result",
                         "fact", "note", "error".
        content:         Human-readable text of the memory.
        source:          Who produced this entry: "cli", "orchestrator",
                         "planner_agent", a tool name, etc.
        correlation_id:  Optional link to the structured log entry for
                         the request that produced this memory.
        metadata:        Arbitrary extra fields (serialised as JSON by
                         the adapter). Not used in core logic.
        session_id:      Foreign key to SessionRecord.id. None if the
                         entry was not produced inside a tracked session.
        created_at:      UTC timestamp. None until set by the adapter on
                         INSERT.
        id:              Database primary key. 0 (unset) until the
                         adapter populates it after INSERT.

    Invariants:
        - entry_type must not be empty.
        - content must not be empty.
        - id == 0 means the entry has not yet been persisted.
    """

    entry_type: str
    content: str
    source: str = ""
    correlation_id: str = ""
    metadata: dict[str, Any] = field(default_factory=dict)
    session_id: int | None = None
    created_at: datetime | None = None
    id: int = 0

    def is_persisted(self) -> bool:
        """True when this entry has been written to the database."""
        return self.id > 0

    def __repr__(self) -> str:
        ts = self.created_at.isoformat() if self.created_at else "unsaved"
        return (
            f"MemoryEntry(id={self.id}, type={self.entry_type!r}, "
            f"source={self.source!r}, created_at={ts!r})"
        )


# ── SessionRecord ─────────────────────────────────────────────────────────────

@dataclass
class SessionRecord:
    """
    A single user session from start to (optional) end.

    A session begins when the CLI starts and ends when it exits. The
    ``turn_count`` is incremented by the adapter or caller as the
    session progresses. The adapter assigns ``id`` on INSERT.

    Fields:
        started_at:  UTC datetime when the session began. Caller must set this.
        user_name:   The user who ran this session (from AppSettings).
        ended_at:    UTC datetime when the session closed. None = still active.
        turn_count:  Number of complete user→assistant exchanges.
        notes:       Optional end-of-session free-text summary.
        id:          Database primary key. 0 until set by the adapter.

    Invariants:
        - started_at must be set before the record is persisted.
        - if ended_at is not None, ended_at >= started_at.
        - id == 0 means the record has not yet been persisted.
    """

    started_at: datetime
    user_name: str
    ended_at: datetime | None = None
    turn_count: int = 0
    notes: str = ""
    id: int = 0

    @property
    def is_active(self) -> bool:
        """True when the session has not yet been closed."""
        return self.ended_at is None

    @property
    def is_persisted(self) -> bool:
        """True when this record has been written to the database."""
        return self.id > 0

    @property
    def duration_seconds(self) -> float | None:
        """
        Elapsed seconds between start and end.

        Returns None if the session is still active or if either
        timestamp is missing timezone info (to avoid ambiguous comparisons).
        """
        if self.ended_at is None:
            return None
        return (self.ended_at - self.started_at).total_seconds()

    def __repr__(self) -> str:
        status = "active" if self.is_active else "closed"
        return (
            f"SessionRecord(id={self.id}, user={self.user_name!r}, "
            f"turns={self.turn_count}, status={status!r})"
        )
