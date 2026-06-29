"""
core/ports/knowledge_store.py — Abstract knowledge storage interface.

This is the architectural firewall between any consumer of the knowledge
base (KnowledgeAgent, future RAG pipeline) and the concrete storage
implementation (SQLiteKnowledgeAdapter, or any future replacement).

Any code that needs to read or write knowledge documents and chunks
imports KnowledgeStorePort only.  No code outside adapters/knowledge/
should import SQLAlchemy or any database-specific type.

Design decisions:
    - All methods are async to match MemoryPort's async contract.
      The port signature remains stable regardless of whether the
      underlying adapter is synchronous (SQLite + aiosqlite) or
      asynchronous (a future remote store).
    - Methods return domain types (KnowledgeDocument, KnowledgeChunk).
      No SQLAlchemy Row objects or raw dicts cross the port boundary.
    - save_* methods return the persisted domain object (with id and
      created_at populated by the adapter).  Callers can chain on the
      returned id without a separate get call.
    - get_document_by_path() and get_document_by_id() return None when
      no match exists rather than raising.  Callers must handle None.
    - get_chunks_for_document() and list_documents() return empty lists
      rather than raising when no data exists.
    - delete_document() returns True if a row was deleted, False if the
      id was not found.  It never raises for a missing id.
    - health_check() mirrors MemoryPort.health_check(): returns True if
      the storage backend is reachable, False otherwise — never raises.

Usage (for implementors):
    from paios.core.ports.knowledge_store import KnowledgeStorePort
    from paios.core.domain.knowledge import KnowledgeDocument, KnowledgeChunk

    class MyKnowledgeAdapter(KnowledgeStorePort):
        async def save_document(self, doc: KnowledgeDocument) -> KnowledgeDocument:
            ...  # persist and return with id + created_at populated

Usage (for callers — inject, never import the adapter directly):
    store: KnowledgeStorePort = get_knowledge_adapter()
    saved = await store.save_document(doc)
    chunks = await store.get_chunks_for_document(saved.id)
"""

from __future__ import annotations

from abc import ABC, abstractmethod

from paios.core.domain.knowledge import KnowledgeChunk, KnowledgeDocument


class KnowledgeStorePort(ABC):
    """
    Abstract interface for PAIOS knowledge storage.

    Every consumer — KnowledgeAgent, future RAG pipeline — depends only
    on this interface.  Concrete storage (SQLite, ChromaDB) lives
    exclusively in adapters/knowledge/.

    Implementor contract:
        - save_* methods must return the persisted object with id and
          created_at populated (as assigned by the database).
        - get_* methods return None / empty lists rather than raising
          when no data exists.  Callers must not assume a non-empty result.
        - delete_document() returns True on success, False when not found.
          It must not raise for a missing id.
        - All methods must be safe to call concurrently (async-safe).
        - health_check() must not raise — return False instead.
    """

    # ── Document operations ───────────────────────────────────────────────

    @abstractmethod
    async def save_document(self, doc: KnowledgeDocument) -> KnowledgeDocument:
        """
        Persist a KnowledgeDocument and return it with id and created_at set.

        If a document with the same file_path already exists the behaviour
        is implementation-defined (upsert or error); callers should check
        get_document_by_path() first to avoid duplicates.

        Args:
            doc: The KnowledgeDocument to persist.  file_path must not
                 be empty.

        Returns:
            The same document with id and created_at populated.

        Raises:
            Must not raise for application-level errors.  Infrastructure
            errors (disk full, DB locked) may propagate as RuntimeError.
        """
        ...

    @abstractmethod
    async def get_document_by_id(self, document_id: int) -> KnowledgeDocument | None:
        """
        Return the KnowledgeDocument with the given primary key, or None.

        Args:
            document_id: The database id of the document to fetch.

        Returns:
            KnowledgeDocument if found, None otherwise.
        """
        ...

    @abstractmethod
    async def get_document_by_path(self, file_path: str) -> KnowledgeDocument | None:
        """
        Return the KnowledgeDocument whose file_path matches, or None.

        The match is exact (case-sensitive).  Callers normalise paths
        (resolve symlinks, use absolute paths) before calling this method.

        Args:
            file_path: Absolute or relative path as stored at ingest time.

        Returns:
            KnowledgeDocument if found, None otherwise.
        """
        ...

    @abstractmethod
    async def list_documents(self) -> list[KnowledgeDocument]:
        """
        Return all indexed KnowledgeDocument rows, ordered by created_at DESC.

        Returns:
            List of KnowledgeDocument objects.  Empty list if none exist.
        """
        ...

    @abstractmethod
    async def delete_document(self, document_id: int) -> bool:
        """
        Delete a document and all its associated chunks.

        The adapter must delete all KnowledgeChunk rows whose document_id
        matches before (or atomically with) deleting the document row,
        to maintain referential integrity.

        Args:
            document_id: Primary key of the document to delete.

        Returns:
            True  if the document existed and was deleted.
            False if no document with that id was found.

        Raises:
            Must not raise for a missing id — return False instead.
            Infrastructure errors may propagate as RuntimeError.
        """
        ...

    # ── Chunk operations ──────────────────────────────────────────────────

    @abstractmethod
    async def save_chunk(self, chunk: KnowledgeChunk) -> KnowledgeChunk:
        """
        Persist a KnowledgeChunk and return it with id and created_at set.

        The referenced document_id must already exist in the store.

        Args:
            chunk: The KnowledgeChunk to persist.  document_id and
                   content must not be empty / zero.

        Returns:
            The same chunk with id and created_at populated.

        Raises:
            Must not raise for application-level errors.  Infrastructure
            errors (DB constraint violation, disk full) may propagate as
            RuntimeError.
        """
        ...

    @abstractmethod
    async def get_chunks_for_document(
        self,
        document_id: int,
        limit: int = 500,
    ) -> list[KnowledgeChunk]:
        """
        Return all chunks belonging to a document, ordered by chunk_index ASC.

        Args:
            document_id: Primary key of the parent document.
            limit:       Maximum number of chunks to return.  Must be >= 1.
                         Defaults to 500 (generous ceiling for a single file).

        Returns:
            List of KnowledgeChunk objects in chunk_index order.
            Empty list if the document has no chunks or does not exist.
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
