"""
tests/unit/test_knowledge_store_port.py

Tests for core/ports/knowledge_store.py — the KnowledgeStorePort
abstract interface.

Two concerns are tested here:

1. Contract enforcement — Python's ABC mechanism must refuse to instantiate
   any class that does not implement all abstract methods.

2. FakeKnowledgeStoreAdapter — a fully controllable in-memory
   implementation of KnowledgeStorePort, defined here and used as a test
   double in other test files (adapter tests use the real adapter; future
   agent / orchestrator tests import FakeKnowledgeStoreAdapter).

All tests are pure Python — no database, no network, no filesystem I/O.

Test structure:
    TestKnowledgeStorePortIsAbstract       — cannot instantiate directly
    TestKnowledgeStorePortContractEnforced — partial impls are rejected
    TestFakeAdapterIsAPort                 — isinstance check passes
    TestFakeAdapterSaveDocument            — save assigns id / created_at
    TestFakeAdapterGetDocumentById         — hit and miss paths
    TestFakeAdapterGetDocumentByPath       — hit and miss paths
    TestFakeAdapterListDocuments           — ordering and empty case
    TestFakeAdapterDeleteDocument          — cascades to chunks; miss→False
    TestFakeAdapterSaveChunk               — save assigns id / created_at
    TestFakeAdapterGetChunksForDocument    — ordering, limit, empty case
    TestFakeAdapterHealthCheck             — returns configured value
    TestFakeAdapterCallCounting            — call counters increment
"""

from __future__ import annotations

import datetime
import pytest

from paios.core.domain.knowledge import KnowledgeChunk, KnowledgeDocument
from paios.core.ports.knowledge_store import KnowledgeStorePort


_UTC = datetime.timezone.utc


def _dt(hour: int = 0) -> datetime.datetime:
    return datetime.datetime(2025, 1, 1, hour, tzinfo=_UTC)


def _doc(path: str = "/notes/test.md", file_type: str = "md") -> KnowledgeDocument:
    return KnowledgeDocument(file_path=path, title="Test Doc", file_type=file_type)


def _chunk(document_id: int, index: int = 0, content: str = "hello") -> KnowledgeChunk:
    return KnowledgeChunk(document_id=document_id, chunk_index=index, content=content)


# ── FakeKnowledgeStoreAdapter — test double ───────────────────────────────────

class FakeKnowledgeStoreAdapter(KnowledgeStorePort):
    """
    Fully controllable in-memory implementation of KnowledgeStorePort.

    Used as a test double wherever a KnowledgeStorePort is required but
    a real database is not desired (e.g. KnowledgeAgent unit tests).

    State is isolated per instance — create a fresh one per test.

    Attributes:
        documents:            All saved KnowledgeDocument objects.
        chunks:               All saved KnowledgeChunk objects.
        healthy:              Configures what health_check() returns.
        save_document_calls:  Count of save_document() invocations.
        save_chunk_calls:     Count of save_chunk() invocations.
    """

    def __init__(self, healthy: bool = True) -> None:
        self._next_doc_id: int = 1
        self._next_chunk_id: int = 1
        self.documents: list[KnowledgeDocument] = []
        self.chunks: list[KnowledgeChunk] = []
        self.healthy: bool = healthy
        self.save_document_calls: int = 0
        self.save_chunk_calls: int = 0

    # ── KnowledgeStorePort implementation ────────────────────────────────

    async def save_document(self, doc: KnowledgeDocument) -> KnowledgeDocument:
        self.save_document_calls += 1
        saved = KnowledgeDocument(
            file_path=doc.file_path,
            title=doc.title,
            file_type=doc.file_type,
            content_hash=doc.content_hash,
            chunk_count=doc.chunk_count,
            created_at=doc.created_at or _dt(),
            indexed_at=doc.indexed_at,
            metadata=dict(doc.metadata),
            id=self._next_doc_id,
        )
        self._next_doc_id += 1
        self.documents.append(saved)
        return saved

    async def get_document_by_id(self, document_id: int) -> KnowledgeDocument | None:
        for doc in self.documents:
            if doc.id == document_id:
                return doc
        return None

    async def get_document_by_path(self, file_path: str) -> KnowledgeDocument | None:
        for doc in self.documents:
            if doc.file_path == file_path:
                return doc
        return None

    async def list_documents(self) -> list[KnowledgeDocument]:
        return list(reversed(self.documents))

    async def delete_document(self, document_id: int) -> bool:
        for i, doc in enumerate(self.documents):
            if doc.id == document_id:
                self.documents.pop(i)
                self.chunks = [c for c in self.chunks if c.document_id != document_id]
                return True
        return False

    async def save_chunk(self, chunk: KnowledgeChunk) -> KnowledgeChunk:
        self.save_chunk_calls += 1
        saved = KnowledgeChunk(
            document_id=chunk.document_id,
            content=chunk.content,
            chunk_index=chunk.chunk_index,
            token_count=chunk.token_count,
            created_at=chunk.created_at or _dt(),
            metadata=dict(chunk.metadata),
            id=self._next_chunk_id,
        )
        self._next_chunk_id += 1
        self.chunks.append(saved)
        return saved

    async def get_chunks_for_document(
        self,
        document_id: int,
        limit: int = 500,
    ) -> list[KnowledgeChunk]:
        matches = [c for c in self.chunks if c.document_id == document_id]
        matches.sort(key=lambda c: c.chunk_index)
        return matches[:limit]

    async def health_check(self) -> bool:
        return self.healthy


# ── Contract enforcement ──────────────────────────────────────────────────────

class TestKnowledgeStorePortIsAbstract:
    """KnowledgeStorePort cannot be instantiated directly."""

    def test_cannot_instantiate_port(self) -> None:
        with pytest.raises(TypeError):
            KnowledgeStorePort()  # type: ignore[abstract]


class TestKnowledgeStorePortContractEnforced:
    """Partial implementations are refused by Python's ABC mechanism."""

    def test_missing_save_document_raises(self) -> None:
        class Partial(KnowledgeStorePort):
            async def get_document_by_id(self, id): return None
            async def get_document_by_path(self, p): return None
            async def list_documents(self): return []
            async def delete_document(self, id): return False
            async def save_chunk(self, c): ...
            async def get_chunks_for_document(self, id, limit=500): return []
            async def health_check(self): return True

        with pytest.raises(TypeError):
            Partial()  # type: ignore[abstract]

    def test_missing_save_chunk_raises(self) -> None:
        class Partial(KnowledgeStorePort):
            async def save_document(self, d): ...
            async def get_document_by_id(self, id): return None
            async def get_document_by_path(self, p): return None
            async def list_documents(self): return []
            async def delete_document(self, id): return False
            async def get_chunks_for_document(self, id, limit=500): return []
            async def health_check(self): return True

        with pytest.raises(TypeError):
            Partial()  # type: ignore[abstract]

    def test_missing_health_check_raises(self) -> None:
        class Partial(KnowledgeStorePort):
            async def save_document(self, d): ...
            async def get_document_by_id(self, id): return None
            async def get_document_by_path(self, p): return None
            async def list_documents(self): return []
            async def delete_document(self, id): return False
            async def save_chunk(self, c): ...
            async def get_chunks_for_document(self, id, limit=500): return []

        with pytest.raises(TypeError):
            Partial()  # type: ignore[abstract]

    def test_missing_delete_document_raises(self) -> None:
        class Partial(KnowledgeStorePort):
            async def save_document(self, d): ...
            async def get_document_by_id(self, id): return None
            async def get_document_by_path(self, p): return None
            async def list_documents(self): return []
            async def save_chunk(self, c): ...
            async def get_chunks_for_document(self, id, limit=500): return []
            async def health_check(self): return True

        with pytest.raises(TypeError):
            Partial()  # type: ignore[abstract]

    def test_missing_list_documents_raises(self) -> None:
        class Partial(KnowledgeStorePort):
            async def save_document(self, d): ...
            async def get_document_by_id(self, id): return None
            async def get_document_by_path(self, p): return None
            async def delete_document(self, id): return False
            async def save_chunk(self, c): ...
            async def get_chunks_for_document(self, id, limit=500): return []
            async def health_check(self): return True

        with pytest.raises(TypeError):
            Partial()  # type: ignore[abstract]

    def test_full_implementation_instantiates(self) -> None:
        adapter = FakeKnowledgeStoreAdapter()
        assert adapter is not None


# ── FakeKnowledgeStoreAdapter tests ──────────────────────────────────────────

class TestFakeAdapterIsAPort:
    """FakeKnowledgeStoreAdapter satisfies the KnowledgeStorePort interface."""

    def test_isinstance_of_knowledge_store_port(self) -> None:
        assert isinstance(FakeKnowledgeStoreAdapter(), KnowledgeStorePort)


class TestFakeAdapterSaveDocument:
    """save_document assigns id and created_at."""

    async def test_returns_document_with_positive_id(self) -> None:
        adapter = FakeKnowledgeStoreAdapter()
        saved = await adapter.save_document(_doc())
        assert saved.id > 0

    async def test_ids_are_unique_and_incrementing(self) -> None:
        adapter = FakeKnowledgeStoreAdapter()
        d1 = await adapter.save_document(_doc("/a.md"))
        d2 = await adapter.save_document(_doc("/b.md"))
        assert d1.id != d2.id
        assert d2.id > d1.id

    async def test_file_path_is_preserved(self) -> None:
        adapter = FakeKnowledgeStoreAdapter()
        saved = await adapter.save_document(_doc("/notes/arch.md"))
        assert saved.file_path == "/notes/arch.md"

    async def test_file_type_is_preserved(self) -> None:
        adapter = FakeKnowledgeStoreAdapter()
        saved = await adapter.save_document(_doc(file_type="pdf"))
        assert saved.file_type == "pdf"

    async def test_metadata_is_copied_not_shared(self) -> None:
        adapter = FakeKnowledgeStoreAdapter()
        meta = {"source": "scan"}
        doc = KnowledgeDocument(file_path="/x.pdf", metadata=meta)
        saved = await adapter.save_document(doc)
        meta["source"] = "changed"
        assert saved.metadata["source"] == "scan"

    async def test_content_hash_is_preserved(self) -> None:
        adapter = FakeKnowledgeStoreAdapter()
        doc = KnowledgeDocument(file_path="/x.md", content_hash="abc123")
        saved = await adapter.save_document(doc)
        assert saved.content_hash == "abc123"

    async def test_created_at_is_set(self) -> None:
        adapter = FakeKnowledgeStoreAdapter()
        doc = KnowledgeDocument(file_path="/x.md")
        saved = await adapter.save_document(doc)
        assert saved.created_at is not None


class TestFakeAdapterGetDocumentById:
    """get_document_by_id returns the document or None."""

    async def test_returns_document_when_found(self) -> None:
        adapter = FakeKnowledgeStoreAdapter()
        saved = await adapter.save_document(_doc())
        result = await adapter.get_document_by_id(saved.id)
        assert result is not None
        assert result.id == saved.id

    async def test_returns_none_when_not_found(self) -> None:
        adapter = FakeKnowledgeStoreAdapter()
        result = await adapter.get_document_by_id(999)
        assert result is None

    async def test_returns_correct_document_when_multiple_exist(self) -> None:
        adapter = FakeKnowledgeStoreAdapter()
        d1 = await adapter.save_document(_doc("/a.md"))
        d2 = await adapter.save_document(_doc("/b.md"))
        result = await adapter.get_document_by_id(d1.id)
        assert result is not None
        assert result.file_path == "/a.md"
        result2 = await adapter.get_document_by_id(d2.id)
        assert result2 is not None
        assert result2.file_path == "/b.md"


class TestFakeAdapterGetDocumentByPath:
    """get_document_by_path returns the document or None."""

    async def test_returns_document_when_path_matches(self) -> None:
        adapter = FakeKnowledgeStoreAdapter()
        await adapter.save_document(_doc("/notes/arch.md"))
        result = await adapter.get_document_by_path("/notes/arch.md")
        assert result is not None
        assert result.file_path == "/notes/arch.md"

    async def test_returns_none_when_path_missing(self) -> None:
        adapter = FakeKnowledgeStoreAdapter()
        result = await adapter.get_document_by_path("/no/such/file.md")
        assert result is None

    async def test_match_is_case_sensitive(self) -> None:
        adapter = FakeKnowledgeStoreAdapter()
        await adapter.save_document(_doc("/Notes/arch.md"))
        result = await adapter.get_document_by_path("/notes/arch.md")
        assert result is None

    async def test_returns_none_on_empty_store(self) -> None:
        adapter = FakeKnowledgeStoreAdapter()
        assert await adapter.get_document_by_path("/x.md") is None


class TestFakeAdapterListDocuments:
    """list_documents returns all documents newest-first."""

    async def test_empty_when_no_documents(self) -> None:
        adapter = FakeKnowledgeStoreAdapter()
        assert await adapter.list_documents() == []

    async def test_returns_all_documents(self) -> None:
        adapter = FakeKnowledgeStoreAdapter()
        await adapter.save_document(_doc("/a.md"))
        await adapter.save_document(_doc("/b.md"))
        docs = await adapter.list_documents()
        assert len(docs) == 2

    async def test_returns_newest_first(self) -> None:
        adapter = FakeKnowledgeStoreAdapter()
        await adapter.save_document(_doc("/first.md"))
        await adapter.save_document(_doc("/second.md"))
        docs = await adapter.list_documents()
        assert docs[0].file_path == "/second.md"
        assert docs[1].file_path == "/first.md"


class TestFakeAdapterDeleteDocument:
    """delete_document returns True on success, False when not found, cascades to chunks."""

    async def test_returns_true_when_document_exists(self) -> None:
        adapter = FakeKnowledgeStoreAdapter()
        saved = await adapter.save_document(_doc())
        result = await adapter.delete_document(saved.id)
        assert result is True

    async def test_document_is_gone_after_delete(self) -> None:
        adapter = FakeKnowledgeStoreAdapter()
        saved = await adapter.save_document(_doc())
        await adapter.delete_document(saved.id)
        assert await adapter.get_document_by_id(saved.id) is None

    async def test_returns_false_when_not_found(self) -> None:
        adapter = FakeKnowledgeStoreAdapter()
        assert await adapter.delete_document(999) is False

    async def test_cascades_to_chunks(self) -> None:
        adapter = FakeKnowledgeStoreAdapter()
        doc = await adapter.save_document(_doc())
        await adapter.save_chunk(_chunk(doc.id, index=0))
        await adapter.save_chunk(_chunk(doc.id, index=1))
        await adapter.delete_document(doc.id)
        remaining = await adapter.get_chunks_for_document(doc.id)
        assert remaining == []

    async def test_only_deletes_chunks_for_target_document(self) -> None:
        adapter = FakeKnowledgeStoreAdapter()
        doc1 = await adapter.save_document(_doc("/a.md"))
        doc2 = await adapter.save_document(_doc("/b.md"))
        await adapter.save_chunk(_chunk(doc1.id))
        await adapter.save_chunk(_chunk(doc2.id))
        await adapter.delete_document(doc1.id)
        # doc2's chunks must survive
        remaining = await adapter.get_chunks_for_document(doc2.id)
        assert len(remaining) == 1

    async def test_does_not_raise_for_missing_id(self) -> None:
        adapter = FakeKnowledgeStoreAdapter()
        # Must return False, not raise
        result = await adapter.delete_document(0)
        assert result is False


class TestFakeAdapterSaveChunk:
    """save_chunk assigns id and created_at."""

    async def test_returns_chunk_with_positive_id(self) -> None:
        adapter = FakeKnowledgeStoreAdapter()
        saved = await adapter.save_chunk(_chunk(document_id=1))
        assert saved.id > 0

    async def test_ids_are_unique_and_incrementing(self) -> None:
        adapter = FakeKnowledgeStoreAdapter()
        c1 = await adapter.save_chunk(_chunk(1, index=0))
        c2 = await adapter.save_chunk(_chunk(1, index=1))
        assert c1.id != c2.id
        assert c2.id > c1.id

    async def test_content_is_preserved(self) -> None:
        adapter = FakeKnowledgeStoreAdapter()
        chunk = KnowledgeChunk(document_id=1, content="important text", chunk_index=0)
        saved = await adapter.save_chunk(chunk)
        assert saved.content == "important text"

    async def test_chunk_index_is_preserved(self) -> None:
        adapter = FakeKnowledgeStoreAdapter()
        saved = await adapter.save_chunk(_chunk(1, index=7))
        assert saved.chunk_index == 7

    async def test_token_count_is_preserved(self) -> None:
        adapter = FakeKnowledgeStoreAdapter()
        chunk = KnowledgeChunk(document_id=1, content="x", chunk_index=0, token_count=128)
        saved = await adapter.save_chunk(chunk)
        assert saved.token_count == 128

    async def test_metadata_is_copied_not_shared(self) -> None:
        adapter = FakeKnowledgeStoreAdapter()
        meta = {"page": 1}
        chunk = KnowledgeChunk(document_id=1, content="y", chunk_index=0, metadata=meta)
        saved = await adapter.save_chunk(chunk)
        meta["page"] = 99
        assert saved.metadata["page"] == 1

    async def test_created_at_is_set(self) -> None:
        adapter = FakeKnowledgeStoreAdapter()
        saved = await adapter.save_chunk(_chunk(1))
        assert saved.created_at is not None

    async def test_document_id_is_preserved(self) -> None:
        adapter = FakeKnowledgeStoreAdapter()
        saved = await adapter.save_chunk(_chunk(document_id=42))
        assert saved.document_id == 42


class TestFakeAdapterGetChunksForDocument:
    """get_chunks_for_document respects limit and ordering."""

    async def test_empty_when_no_chunks(self) -> None:
        adapter = FakeKnowledgeStoreAdapter()
        assert await adapter.get_chunks_for_document(1) == []

    async def test_returns_chunks_ordered_by_chunk_index(self) -> None:
        adapter = FakeKnowledgeStoreAdapter()
        await adapter.save_chunk(_chunk(1, index=2, content="third"))
        await adapter.save_chunk(_chunk(1, index=0, content="first"))
        await adapter.save_chunk(_chunk(1, index=1, content="second"))
        chunks = await adapter.get_chunks_for_document(1)
        assert [c.content for c in chunks] == ["first", "second", "third"]

    async def test_respects_limit(self) -> None:
        adapter = FakeKnowledgeStoreAdapter()
        for i in range(5):
            await adapter.save_chunk(_chunk(1, index=i, content=f"chunk {i}"))
        result = await adapter.get_chunks_for_document(1, limit=3)
        assert len(result) == 3

    async def test_returns_only_chunks_for_target_document(self) -> None:
        adapter = FakeKnowledgeStoreAdapter()
        await adapter.save_chunk(_chunk(document_id=1, index=0))
        await adapter.save_chunk(_chunk(document_id=2, index=0))
        chunks = await adapter.get_chunks_for_document(1)
        assert len(chunks) == 1
        assert chunks[0].document_id == 1

    async def test_empty_for_unknown_document_id(self) -> None:
        adapter = FakeKnowledgeStoreAdapter()
        await adapter.save_chunk(_chunk(document_id=1))
        assert await adapter.get_chunks_for_document(99) == []


class TestFakeAdapterHealthCheck:
    """health_check returns the configured value."""

    async def test_returns_true_when_healthy(self) -> None:
        adapter = FakeKnowledgeStoreAdapter(healthy=True)
        assert await adapter.health_check() is True

    async def test_returns_false_when_unhealthy(self) -> None:
        adapter = FakeKnowledgeStoreAdapter(healthy=False)
        assert await adapter.health_check() is False


class TestFakeAdapterCallCounting:
    """save_* call counters increment correctly."""

    async def test_save_document_call_count(self) -> None:
        adapter = FakeKnowledgeStoreAdapter()
        await adapter.save_document(_doc("/a.md"))
        await adapter.save_document(_doc("/b.md"))
        assert adapter.save_document_calls == 2

    async def test_save_chunk_call_count(self) -> None:
        adapter = FakeKnowledgeStoreAdapter()
        await adapter.save_chunk(_chunk(1, index=0))
        await adapter.save_chunk(_chunk(1, index=1))
        await adapter.save_chunk(_chunk(1, index=2))
        assert adapter.save_chunk_calls == 3

    async def test_counters_start_at_zero(self) -> None:
        adapter = FakeKnowledgeStoreAdapter()
        assert adapter.save_document_calls == 0
        assert adapter.save_chunk_calls == 0
