"""
adapters/knowledge/sqlite_knowledge.py — SQLite implementation of KnowledgeStorePort.

This is the ONLY file in the codebase that imports SQLAlchemy session or engine
types for the knowledge store. All other code interacts with KnowledgeStorePort.

Responsibilities:
    - Create the database schema on first use (create_all is idempotent).
    - Implement every KnowledgeStorePort method against the two ORM tables
      defined in adapters/knowledge/models.py.
    - Convert between SQLAlchemy Row objects and domain dataclasses
      (KnowledgeDocument, KnowledgeChunk).
    - Ensure all datetime values are stored and returned as UTC-aware.

Architecture:
    SQLiteKnowledgeAdapter depends only on:
        - paios.core.ports.knowledge_store  (KnowledgeStorePort interface)
        - paios.core.domain.knowledge       (KnowledgeDocument, KnowledgeChunk)
        - paios.adapters.knowledge.models   (ORM table classes, Base)
        - paios.observability.logger        (structured logging)
        - sqlalchemy (async engine + session)
        - aiosqlite  (async SQLite driver)

    No imports from agents/, orchestrator/, tools/, or cli/.

Usage::

    adapter = SQLiteKnowledgeAdapter(database_url="sqlite+aiosqlite:///path/to/db")
    await adapter.initialise()   # creates tables if they don't exist

    doc = KnowledgeDocument(title="Notes", file_path="/notes/arch.md", file_type="md")
    saved = await adapter.save_document(doc)
    print(saved.id)   # > 0
"""

from __future__ import annotations

import datetime

from sqlalchemy import delete, select, text
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker, create_async_engine

from paios.adapters.knowledge.models import Base, KnowledgeChunkRow, KnowledgeDocumentRow
from paios.core.domain.knowledge import KnowledgeChunk, KnowledgeDocument
from paios.core.ports.knowledge_store import KnowledgeStorePort
from paios.observability.logger import get_logger

log = get_logger(__name__)


def _utc_now() -> datetime.datetime:
    """Return the current UTC time as a timezone-aware datetime."""
    return datetime.datetime.now(datetime.timezone.utc)


def _ensure_utc(dt: datetime.datetime) -> datetime.datetime:
    """Attach UTC tzinfo to a naive datetime; return aware datetimes unchanged."""
    if dt.tzinfo is None:
        return dt.replace(tzinfo=datetime.timezone.utc)
    return dt


def _row_to_document(row: KnowledgeDocumentRow) -> KnowledgeDocument:
    """Convert a KnowledgeDocumentRow ORM object to a KnowledgeDocument domain object."""
    return KnowledgeDocument(
        id=row.id,
        file_path=row.file_path,
        title=row.title or "",
        file_type=row.file_type or "",
        content_hash=row.content_hash or "",
        chunk_count=row.chunk_count,
        created_at=_ensure_utc(row.created_at),
        indexed_at=_ensure_utc(row.indexed_at) if row.indexed_at is not None else None,
        metadata=dict(row.metadata_json) if row.metadata_json else {},
    )


def _row_to_chunk(row: KnowledgeChunkRow) -> KnowledgeChunk:
    """Convert a KnowledgeChunkRow ORM object to a KnowledgeChunk domain object."""
    return KnowledgeChunk(
        id=row.id,
        document_id=row.document_id,
        content=row.content,
        chunk_index=row.chunk_index,
        token_count=row.token_count,
        created_at=_ensure_utc(row.created_at),
        metadata=dict(row.metadata_json) if row.metadata_json else {},
    )


class SQLiteKnowledgeAdapter(KnowledgeStorePort):
    """
    SQLite-backed implementation of the KnowledgeStorePort interface.

    Uses SQLAlchemy 2.0 async API with the aiosqlite driver. The database
    file is created automatically if it does not exist; schema tables are
    created on the first call to ``initialise()``.

    Dependency injection:
        Pass ``database_url`` at construction time. In production this comes
        from settings; in unit tests pass ``"sqlite+aiosqlite:///:memory:"``
        for a fresh in-memory database per test.
    """

    def __init__(self, database_url: str) -> None:
        self._database_url = database_url
        self._engine = create_async_engine(database_url, echo=False, future=True)
        self._session_factory: async_sessionmaker[AsyncSession] = async_sessionmaker(
            bind=self._engine,
            expire_on_commit=False,
            class_=AsyncSession,
        )
        self._initialised = False
        log.info("sqlite_knowledge_adapter_created", url=database_url)

    # ── Lifecycle ──────────────────────────────────────────────────────────

    async def initialise(self) -> None:
        """
        Create all database tables if they do not already exist.

        Idempotent — safe to call multiple times. Must be called once before
        any other method. The factory calls this automatically.
        """
        async with self._engine.begin() as conn:
            await conn.run_sync(Base.metadata.create_all)
        self._initialised = True
        log.info("sqlite_knowledge_schema_ready", url=self._database_url)

    # ── Document operations ────────────────────────────────────────────────

    async def save_document(self, doc: KnowledgeDocument) -> KnowledgeDocument:
        """INSERT a new KnowledgeDocument row and return it with id + created_at set."""
        created_at = doc.created_at if doc.created_at is not None else _utc_now()

        row = KnowledgeDocumentRow(
            file_path=doc.file_path,
            title=doc.title,
            file_type=doc.file_type,
            content_hash=doc.content_hash,
            chunk_count=doc.chunk_count,
            created_at=created_at,
            indexed_at=doc.indexed_at,
            metadata_json=doc.metadata,
        )

        async with self._session_factory() as session:
            async with session.begin():
                session.add(row)
            await session.refresh(row)

        log.debug("knowledge_document_saved", id=row.id, path=doc.file_path)
        return _row_to_document(row)

    async def get_document_by_id(self, document_id: int) -> KnowledgeDocument | None:
        """Return the KnowledgeDocument with the given primary key, or None."""
        async with self._session_factory() as session:
            row = await session.get(KnowledgeDocumentRow, document_id)
        return _row_to_document(row) if row is not None else None

    async def get_document_by_path(self, file_path: str) -> KnowledgeDocument | None:
        """Return the KnowledgeDocument whose file_path matches exactly, or None."""
        async with self._session_factory() as session:
            stmt = select(KnowledgeDocumentRow).where(
                KnowledgeDocumentRow.file_path == file_path
            )
            result = await session.execute(stmt)
            row = result.scalar_one_or_none()
        return _row_to_document(row) if row is not None else None

    async def list_documents(self) -> list[KnowledgeDocument]:
        """Return all documents ordered by created_at DESC."""
        async with self._session_factory() as session:
            stmt = select(KnowledgeDocumentRow).order_by(
                KnowledgeDocumentRow.created_at.desc()
            )
            result = await session.execute(stmt)
            rows = result.scalars().all()
        return [_row_to_document(r) for r in rows]

    async def delete_document(self, document_id: int) -> bool:
        """
        Delete a document and all its associated chunks.

        Chunks are deleted first via an explicit DELETE (CASCADE is set on
        the FK, but we delete explicitly for clarity and portability).

        Returns True if deleted, False if not found.
        """
        async with self._session_factory() as session:
            async with session.begin():
                row = await session.get(KnowledgeDocumentRow, document_id)
                if row is None:
                    return False

                # Delete chunks first (FK cascade also handles this, belt+suspenders)
                await session.execute(
                    delete(KnowledgeChunkRow).where(
                        KnowledgeChunkRow.document_id == document_id
                    )
                )
                await session.delete(row)

        log.debug("knowledge_document_deleted", id=document_id)
        return True

    # ── Chunk operations ───────────────────────────────────────────────────

    async def save_chunk(self, chunk: KnowledgeChunk) -> KnowledgeChunk:
        """INSERT a new KnowledgeChunk row and return it with id + created_at set."""
        created_at = chunk.created_at if chunk.created_at is not None else _utc_now()

        row = KnowledgeChunkRow(
            document_id=chunk.document_id,
            content=chunk.content,
            chunk_index=chunk.chunk_index,
            token_count=chunk.token_count,
            created_at=created_at,
            metadata_json=chunk.metadata,
        )

        async with self._session_factory() as session:
            async with session.begin():
                session.add(row)
            await session.refresh(row)

        log.debug(
            "knowledge_chunk_saved",
            id=row.id,
            document_id=chunk.document_id,
            chunk_index=chunk.chunk_index,
        )
        return _row_to_chunk(row)

    async def get_chunks_for_document(
        self,
        document_id: int,
        limit: int = 500,
    ) -> list[KnowledgeChunk]:
        """Return chunks for a document ordered by chunk_index ASC, up to limit."""
        async with self._session_factory() as session:
            stmt = (
                select(KnowledgeChunkRow)
                .where(KnowledgeChunkRow.document_id == document_id)
                .order_by(KnowledgeChunkRow.chunk_index.asc())
                .limit(limit)
            )
            result = await session.execute(stmt)
            rows = result.scalars().all()
        return [_row_to_chunk(r) for r in rows]

    # ── Infrastructure ─────────────────────────────────────────────────────

    async def health_check(self) -> bool:
        """Execute a trivial SQL query. Returns True on success, False on any exception."""
        try:
            async with self._session_factory() as session:
                await session.execute(text("SELECT 1"))
            return True
        except Exception as exc:  # noqa: BLE001
            log.warning("knowledge_health_check_failed", error=str(exc))
            return False
