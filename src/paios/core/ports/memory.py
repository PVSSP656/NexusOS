"""
core/ports/memory.py — Abstract memory repository interface.

This is the architectural firewall between any consumer of persistent
memory (Orchestrator, agents, future MemoryAgent) and the concrete
storage implementation (SQLiteMemoryAdapter, or any future replacement).

Any code that needs to read or write memory imports MemoryPort only.
No code outside adapters/memory/ should import from SQLAlchemy or
reference any database-specific type.

Design decisions:
    - All methods are async to match LLMProvider's async contract.
      Even though SQLite is synchronous, the aiosqlite driver wraps it
      in a thread pool. Keeping the port async means the Orchestrator
      and agents can await memory calls without blocking the event loop,
      and the signature is unchanged if a remote store is added later.
    - Methods return domain types (MemoryEntry, SessionRecord, int).
      No SQLAlchemy Row objects or raw dicts cross the port boundary.
    - save_* methods return the persisted domain object (with id and
      created_at populated by the adapter). This lets callers chain
      on the returned id without a separate get call.
    - search_entries uses a plain substring/keyword query for Phase 4.
      Phase 6 (ChromaDB) will introduce a VectorStore port for semantic
      search; this method's adapter implementation will be replaced
      without touching the port signature.
    - get_study_streak() encapsulates streak logic behind the port so
      the SQL query stays in the adapter and agents treat it as a
      black-box integer.
    - health_check() mirrors LLMProvider.health_check(): returns True
      if the storage backend is reachable, False otherwise — never raises.

Usage (for implementors):
    from paios.core.ports.memory import MemoryPort
    from paios.core.domain.memory import MemoryEntry, SessionRecord

    class MyMemoryAdapter(MemoryPort):
        async def save_entry(self, entry: MemoryEntry) -> MemoryEntry:
            ...  # persist and return with id + created_at populated

Usage (for callers — inject, never import the adapter directly):
    memory: MemoryPort = get_memory_adapter()
    saved = await memory.save_entry(entry)
    entries = await memory.get_recent_entries(limit=10)
"""

from __future__ import annotations

from abc import ABC, abstractmethod

from paios.core.domain.memory import MemoryEntry, SessionRecord


class MemoryPort(ABC):
    """
    Abstract interface for PAIOS persistent memory storage.

    Every consumer — Orchestrator, BaseAgent subclasses, future
    MemoryAgent — depends only on this interface. Concrete storage
    (SQLite, PostgreSQL, Redis) lives exclusively in adapters/memory/.

    Implementor contract:
        - save_* methods must return the persisted object with id and
          created_at populated (as assigned by the database).
        - get_* methods return empty lists / 0 rather than raising when
          no data exists. Callers must not assume a non-empty result.
        - All methods must be safe to call concurrently (async-safe).
        - health_check() must not raise — return False instead.
    """

    # ── Write operations ──────────────────────────────────────────────────

    @abstractmethod
    async def save_entry(self, entry: MemoryEntry) -> MemoryEntry:
        """
        Persist a MemoryEntry and return it with id and created_at set.

        The adapter assigns the primary key and UTC timestamp; the caller
        does not need to set them. If entry.id is already > 0, behaviour
        is implementation-defined (upsert or insert-only).

        Args:
            entry: The MemoryEntry to persist. entry_type and content
                   must not be empty.

        Returns:
            The same entry with id and created_at populated.

        Raises:
            Must not raise for application-level errors. Infrastructure
            errors (disk full, DB locked) may propagate as RuntimeError.
        """
        ...

    @abstractmethod
    async def save_session(self, record: SessionRecord) -> SessionRecord:
        """
        Persist or update a SessionRecord.

        On initial save (record.id == 0): INSERT, set id on return.
        On update (record.id > 0): UPDATE the existing row (to record
        ended_at and final turn_count when the session closes).

        Args:
            record: The SessionRecord to persist or update.

        Returns:
            The record with id populated (on first save) or unchanged id
            (on update).
        """
        ...

    # ── Read operations ───────────────────────────────────────────────────

    @abstractmethod
    async def get_recent_entries(
        self,
        limit: int = 20,
        entry_type: str | None = None,
    ) -> list[MemoryEntry]:
        """
        Return the most recent MemoryEntry rows, newest first.

        Args:
            limit:      Maximum number of entries to return. Must be >= 1.
            entry_type: If provided, filter to only entries of this type.
                        If None, all entry types are returned.

        Returns:
            List of MemoryEntry objects, ordered by created_at DESC.
            Empty list if no entries match.
        """
        ...

    @abstractmethod
    async def search_entries(
        self,
        query: str,
        limit: int = 10,
    ) -> list[MemoryEntry]:
        """
        Return entries whose content contains the query string.

        Phase 4 implementation: case-insensitive substring match (SQL LIKE).
        Phase 6 replacement: semantic vector search via ChromaDB adapter.

        Args:
            query: Substring to search for. Whitespace-stripped by caller.
                   Empty query returns an empty list.
            limit: Maximum number of results to return. Must be >= 1.

        Returns:
            List of matching MemoryEntry objects, ordered by created_at DESC.
            Empty list if no entries match or query is empty.
        """
        ...

    @abstractmethod
    async def get_session_history(
        self,
        limit: int = 50,
    ) -> list[SessionRecord]:
        """
        Return the most recent SessionRecord rows, newest first.

        Args:
            limit: Maximum number of sessions to return. Must be >= 1.

        Returns:
            List of SessionRecord objects, ordered by started_at DESC.
            Empty list if no sessions exist.
        """
        ...

    @abstractmethod
    async def get_study_streak(self) -> int:
        """
        Return the current consecutive-day study streak.

        A "study day" is any calendar day (local time) on which at least
        one session was started. The streak counts backward from today;
        it resets to 0 if yesterday has no session.

        Returns:
            Integer >= 0. 0 means no activity today or yesterday.
            1 means activity today (or yesterday) but not the day before.
        """
        ...

    # ── Infrastructure ────────────────────────────────────────────────────

    @abstractmethod
    async def health_check(self) -> bool:
        """
        Verify the storage backend is reachable and operational.

        Returns:
            True if the backend is healthy.
            False if it is unreachable or misconfigured.
            Must not raise — swallow exceptions and return False.
        """
        ...
