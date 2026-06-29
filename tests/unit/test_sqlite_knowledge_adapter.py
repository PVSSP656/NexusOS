"""
tests/unit/test_sqlite_knowledge_adapter.py

Unit tests for adapters/knowledge/sqlite_knowledge.py — the
SQLiteKnowledgeAdapter concrete implementation of KnowledgeStorePort.

All tests use an in-memory SQLite database (sqlite+aiosqlite:///:memory:)
so they are fast, isolated, and leave no files on disk.

Test groups:
    1. Lifecycle       — initialise() and health_check()
    2. save_document   — INSERT, id/created_at assignment, field round-trip
    3. get_document_by_id    — found / not-found
    4. get_document_by_path  — found / not-found / exact match
    5. list_documents  — empty, single, multiple ordering
    6. delete_document — found, not-found, cascade deletes chunks
    7. save_chunk      — INSERT, id/created_at assignment, field round-trip
    8. get_chunks_for_document — ordering, limit, no chunks, wrong doc
    9. UTC datetime    — naive datetimes get UTC tzinfo on round-trip
   10. metadata        — dict round-trips through JSON column
"""

from __future__ import annotations

import datetime

import pytest

from paios.adapters.knowledge.sqlite_knowledge import SQLiteKnowledgeAdapter
from paios.core.domain.knowledge import KnowledgeChunk, KnowledgeDocument

# ── Helpers ───────────────────────────────────────────────────────────────────

IN_MEMORY = "sqlite+aiosqlite:///:memory:"


def _utc_now() -> datetime.datetime:
    return datetime.datetime.now(datetime.timezone.utc)


def _make_doc(**kwargs) -> KnowledgeDocument:
    defaults = dict(
        file_path="/notes/test.md",
        title="Test Doc",
        file_type="md",
        content_hash="abc123",
    )
    defaults.update(kwargs)
    return KnowledgeDocument(**defaults)


def _make_chunk(document_id: int, **kwargs) -> KnowledgeChunk:
    defaults = dict(
        document_id=document_id,
        content="This is a test chunk.",
        chunk_index=0,
        token_count=5,
    )
    defaults.update(kwargs)
    return KnowledgeChunk(**defaults)


# ── Fixtures ──────────────────────────────────────────────────────────────────

@pytest.fixture
async def adapter() -> SQLiteKnowledgeAdapter:
    """Fresh in-memory adapter, schema created."""
    a = SQLiteKnowledgeAdapter(database_url=IN_MEMORY)
    await a.initialise()
    return a


@pytest.fixture
async def saved_doc(adapter: SQLiteKnowledgeAdapter) -> KnowledgeDocument:
    """A persisted KnowledgeDocument for reuse in chunk tests."""
    return await adapter.save_document(_make_doc())


# ── 1. Lifecycle ──────────────────────────────────────────────────────────────

class TestLifecycle:
    async def test_initialise_is_idempotent(self) -> None:
        a = SQLiteKnowledgeAdapter(database_url=IN_MEMORY)
        await a.initialise()
        await a.initialise()  # second call must not raise
        assert a._initialised is True

    async def test_health_check_returns_true(self, adapter: SQLiteKnowledgeAdapter) -> None:
        assert await adapter.health_check() is True

    async def test_health_check_fails_gracefully(self) -> None:
        a = SQLiteKnowledgeAdapter(database_url="sqlite+aiosqlite:////nonexistent/path/db.sqlite")
        result = await a.health_check()
        assert result is False


# ── 2. save_document ──────────────────────────────────────────────────────────

class TestSaveDocument:
    async def test_returns_document_with_id(self, adapter: SQLiteKnowledgeAdapter) -> None:
        saved = await adapter.save_document(_make_doc())
        assert saved.id > 0
        assert saved.is_persisted

    async def test_created_at_set_on_return(self, adapter: SQLiteKnowledgeAdapter) -> None:
        saved = await adapter.save_document(_make_doc())
        assert saved.created_at is not None
        assert saved.created_at.tzinfo is not None

    async def test_fields_round_trip(self, adapter: SQLiteKnowledgeAdapter) -> None:
        doc = _make_doc(
            file_path="/docs/arch.pdf",
            title="Architecture",
            file_type="pdf",
            content_hash="deadbeef",
            chunk_count=0,
        )
        saved = await adapter.save_document(doc)
        assert saved.file_path == "/docs/arch.pdf"
        assert saved.title == "Architecture"
        assert saved.file_type == "pdf"
        assert saved.content_hash == "deadbeef"

    async def test_explicit_created_at_is_preserved(self, adapter: SQLiteKnowledgeAdapter) -> None:
        ts = datetime.datetime(2024, 1, 15, 10, 0, 0, tzinfo=datetime.timezone.utc)
        doc = _make_doc(created_at=ts)
        saved = await adapter.save_document(doc)
        assert saved.created_at == ts

    async def test_indexed_at_none_by_default(self, adapter: SQLiteKnowledgeAdapter) -> None:
        saved = await adapter.save_document(_make_doc())
        assert saved.indexed_at is None

    async def test_indexed_at_round_trip(self, adapter: SQLiteKnowledgeAdapter) -> None:
        ts = datetime.datetime(2024, 6, 1, 12, 0, 0, tzinfo=datetime.timezone.utc)
        doc = _make_doc(indexed_at=ts)
        saved = await adapter.save_document(doc)
        assert saved.indexed_at is not None
        assert abs((saved.indexed_at - ts).total_seconds()) < 1

    async def test_ids_are_unique(self, adapter: SQLiteKnowledgeAdapter) -> None:
        a = await adapter.save_document(_make_doc(file_path="/a.md"))
        b = await adapter.save_document(_make_doc(file_path="/b.md"))
        assert a.id != b.id

    async def test_metadata_round_trip(self, adapter: SQLiteKnowledgeAdapter) -> None:
        meta = {"source": "github", "stars": 42}
        saved = await adapter.save_document(_make_doc(metadata=meta))
        assert saved.metadata == meta


# ── 3. get_document_by_id ─────────────────────────────────────────────────────

class TestGetDocumentById:
    async def test_returns_document(self, adapter: SQLiteKnowledgeAdapter, saved_doc: KnowledgeDocument) -> None:
        fetched = await adapter.get_document_by_id(saved_doc.id)
        assert fetched is not None
        assert fetched.id == saved_doc.id
        assert fetched.file_path == saved_doc.file_path

    async def test_returns_none_for_missing_id(self, adapter: SQLiteKnowledgeAdapter) -> None:
        result = await adapter.get_document_by_id(99999)
        assert result is None

    async def test_fields_match_saved(self, adapter: SQLiteKnowledgeAdapter) -> None:
        doc = _make_doc(title="Specific Title", file_type="txt")
        saved = await adapter.save_document(doc)
        fetched = await adapter.get_document_by_id(saved.id)
        assert fetched is not None
        assert fetched.title == "Specific Title"
        assert fetched.file_type == "txt"


# ── 4. get_document_by_path ───────────────────────────────────────────────────

class TestGetDocumentByPath:
    async def test_returns_document(self, adapter: SQLiteKnowledgeAdapter) -> None:
        await adapter.save_document(_make_doc(file_path="/notes/find_me.md"))
        found = await adapter.get_document_by_path("/notes/find_me.md")
        assert found is not None
        assert found.file_path == "/notes/find_me.md"

    async def test_returns_none_for_unknown_path(self, adapter: SQLiteKnowledgeAdapter) -> None:
        result = await adapter.get_document_by_path("/does/not/exist.md")
        assert result is None

    async def test_match_is_exact(self, adapter: SQLiteKnowledgeAdapter) -> None:
        await adapter.save_document(_make_doc(file_path="/notes/exact.md"))
        # Partial path must not match
        result = await adapter.get_document_by_path("/notes/exact")
        assert result is None

    async def test_case_sensitive(self, adapter: SQLiteKnowledgeAdapter) -> None:
        await adapter.save_document(_make_doc(file_path="/notes/Case.md"))
        result = await adapter.get_document_by_path("/notes/case.md")
        assert result is None


# ── 5. list_documents ─────────────────────────────────────────────────────────

class TestListDocuments:
    async def test_empty_returns_empty_list(self, adapter: SQLiteKnowledgeAdapter) -> None:
        result = await adapter.list_documents()
        assert result == []

    async def test_returns_single_document(self, adapter: SQLiteKnowledgeAdapter) -> None:
        await adapter.save_document(_make_doc())
        result = await adapter.list_documents()
        assert len(result) == 1

    async def test_returns_all_documents(self, adapter: SQLiteKnowledgeAdapter) -> None:
        for i in range(5):
            await adapter.save_document(_make_doc(file_path=f"/doc{i}.md"))
        result = await adapter.list_documents()
        assert len(result) == 5

    async def test_ordered_newest_first(self, adapter: SQLiteKnowledgeAdapter) -> None:
        base = datetime.datetime(2024, 1, 1, tzinfo=datetime.timezone.utc)
        for i in range(3):
            ts = base + datetime.timedelta(hours=i)
            await adapter.save_document(_make_doc(file_path=f"/doc{i}.md", created_at=ts))
        result = await adapter.list_documents()
        assert result[0].file_path == "/doc2.md"
        assert result[-1].file_path == "/doc0.md"

    async def test_returns_domain_objects(self, adapter: SQLiteKnowledgeAdapter) -> None:
        await adapter.save_document(_make_doc())
        result = await adapter.list_documents()
        assert isinstance(result[0], KnowledgeDocument)


# ── 6. delete_document ────────────────────────────────────────────────────────

class TestDeleteDocument:
    async def test_returns_true_on_success(self, adapter: SQLiteKnowledgeAdapter, saved_doc: KnowledgeDocument) -> None:
        result = await adapter.delete_document(saved_doc.id)
        assert result is True

    async def test_document_no_longer_findable(self, adapter: SQLiteKnowledgeAdapter, saved_doc: KnowledgeDocument) -> None:
        await adapter.delete_document(saved_doc.id)
        fetched = await adapter.get_document_by_id(saved_doc.id)
        assert fetched is None

    async def test_returns_false_for_missing_id(self, adapter: SQLiteKnowledgeAdapter) -> None:
        result = await adapter.delete_document(99999)
        assert result is False

    async def test_cascades_to_chunks(self, adapter: SQLiteKnowledgeAdapter, saved_doc: KnowledgeDocument) -> None:
        for i in range(3):
            await adapter.save_chunk(_make_chunk(saved_doc.id, chunk_index=i))
        await adapter.delete_document(saved_doc.id)
        chunks = await adapter.get_chunks_for_document(saved_doc.id)
        assert chunks == []

    async def test_does_not_delete_other_documents(self, adapter: SQLiteKnowledgeAdapter) -> None:
        doc_a = await adapter.save_document(_make_doc(file_path="/a.md"))
        doc_b = await adapter.save_document(_make_doc(file_path="/b.md"))
        await adapter.delete_document(doc_a.id)
        assert await adapter.get_document_by_id(doc_b.id) is not None

    async def test_double_delete_returns_false(self, adapter: SQLiteKnowledgeAdapter, saved_doc: KnowledgeDocument) -> None:
        await adapter.delete_document(saved_doc.id)
        result = await adapter.delete_document(saved_doc.id)
        assert result is False


# ── 7. save_chunk ─────────────────────────────────────────────────────────────

class TestSaveChunk:
    async def test_returns_chunk_with_id(self, adapter: SQLiteKnowledgeAdapter, saved_doc: KnowledgeDocument) -> None:
        chunk = await adapter.save_chunk(_make_chunk(saved_doc.id))
        assert chunk.id > 0
        assert chunk.is_persisted

    async def test_created_at_set(self, adapter: SQLiteKnowledgeAdapter, saved_doc: KnowledgeDocument) -> None:
        chunk = await adapter.save_chunk(_make_chunk(saved_doc.id))
        assert chunk.created_at is not None
        assert chunk.created_at.tzinfo is not None

    async def test_fields_round_trip(self, adapter: SQLiteKnowledgeAdapter, saved_doc: KnowledgeDocument) -> None:
        chunk = await adapter.save_chunk(
            _make_chunk(
                saved_doc.id,
                content="Hello world",
                chunk_index=3,
                token_count=2,
            )
        )
        assert chunk.content == "Hello world"
        assert chunk.chunk_index == 3
        assert chunk.token_count == 2
        assert chunk.document_id == saved_doc.id

    async def test_metadata_round_trip(self, adapter: SQLiteKnowledgeAdapter, saved_doc: KnowledgeDocument) -> None:
        meta = {"page": 5, "heading": "Introduction"}
        chunk = await adapter.save_chunk(_make_chunk(saved_doc.id, metadata=meta))
        assert chunk.metadata == meta

    async def test_explicit_created_at_preserved(self, adapter: SQLiteKnowledgeAdapter, saved_doc: KnowledgeDocument) -> None:
        ts = datetime.datetime(2024, 3, 10, 8, 0, 0, tzinfo=datetime.timezone.utc)
        chunk = await adapter.save_chunk(_make_chunk(saved_doc.id, created_at=ts))
        assert chunk.created_at == ts

    async def test_ids_are_unique(self, adapter: SQLiteKnowledgeAdapter, saved_doc: KnowledgeDocument) -> None:
        a = await adapter.save_chunk(_make_chunk(saved_doc.id, chunk_index=0))
        b = await adapter.save_chunk(_make_chunk(saved_doc.id, chunk_index=1))
        assert a.id != b.id


# ── 8. get_chunks_for_document ────────────────────────────────────────────────

class TestGetChunksForDocument:
    async def test_empty_when_no_chunks(self, adapter: SQLiteKnowledgeAdapter, saved_doc: KnowledgeDocument) -> None:
        result = await adapter.get_chunks_for_document(saved_doc.id)
        assert result == []

    async def test_empty_for_unknown_document(self, adapter: SQLiteKnowledgeAdapter) -> None:
        result = await adapter.get_chunks_for_document(99999)
        assert result == []

    async def test_returns_chunks_for_document(self, adapter: SQLiteKnowledgeAdapter, saved_doc: KnowledgeDocument) -> None:
        for i in range(3):
            await adapter.save_chunk(_make_chunk(saved_doc.id, chunk_index=i, content=f"chunk {i}"))
        result = await adapter.get_chunks_for_document(saved_doc.id)
        assert len(result) == 3

    async def test_ordered_by_chunk_index_asc(self, adapter: SQLiteKnowledgeAdapter, saved_doc: KnowledgeDocument) -> None:
        # Insert in reverse order
        for i in reversed(range(5)):
            await adapter.save_chunk(_make_chunk(saved_doc.id, chunk_index=i, content=f"c{i}"))
        result = await adapter.get_chunks_for_document(saved_doc.id)
        indices = [c.chunk_index for c in result]
        assert indices == sorted(indices)

    async def test_limit_is_respected(self, adapter: SQLiteKnowledgeAdapter, saved_doc: KnowledgeDocument) -> None:
        for i in range(10):
            await adapter.save_chunk(_make_chunk(saved_doc.id, chunk_index=i))
        result = await adapter.get_chunks_for_document(saved_doc.id, limit=3)
        assert len(result) == 3

    async def test_does_not_return_other_docs_chunks(self, adapter: SQLiteKnowledgeAdapter) -> None:
        doc_a = await adapter.save_document(_make_doc(file_path="/a.md"))
        doc_b = await adapter.save_document(_make_doc(file_path="/b.md"))
        await adapter.save_chunk(_make_chunk(doc_a.id, content="chunk for a"))
        result = await adapter.get_chunks_for_document(doc_b.id)
        assert result == []

    async def test_returns_domain_objects(self, adapter: SQLiteKnowledgeAdapter, saved_doc: KnowledgeDocument) -> None:
        await adapter.save_chunk(_make_chunk(saved_doc.id))
        result = await adapter.get_chunks_for_document(saved_doc.id)
        assert isinstance(result[0], KnowledgeChunk)


# ── 9. UTC datetime handling ──────────────────────────────────────────────────

class TestUTCDatetime:
    async def test_naive_created_at_gets_utc(self, adapter: SQLiteKnowledgeAdapter) -> None:
        naive = datetime.datetime(2024, 5, 1, 9, 0, 0)  # no tzinfo
        saved = await adapter.save_document(_make_doc(created_at=naive))
        assert saved.created_at.tzinfo is not None

    async def test_chunk_naive_created_at_gets_utc(self, adapter: SQLiteKnowledgeAdapter, saved_doc: KnowledgeDocument) -> None:
        naive = datetime.datetime(2024, 5, 1, 9, 0, 0)
        chunk = await adapter.save_chunk(_make_chunk(saved_doc.id, created_at=naive))
        assert chunk.created_at.tzinfo is not None

    async def test_document_created_at_is_utc_aware_when_unset(self, adapter: SQLiteKnowledgeAdapter) -> None:
        saved = await adapter.save_document(_make_doc())
        assert saved.created_at.tzinfo == datetime.timezone.utc

    async def test_fetched_document_created_at_is_utc_aware(self, adapter: SQLiteKnowledgeAdapter) -> None:
        saved = await adapter.save_document(_make_doc())
        fetched = await adapter.get_document_by_id(saved.id)
        assert fetched is not None
        assert fetched.created_at.tzinfo is not None
