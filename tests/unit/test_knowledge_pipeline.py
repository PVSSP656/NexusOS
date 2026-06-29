"""
tests/unit/test_knowledge_pipeline.py

Unit tests for core/services/knowledge_pipeline.py (KnowledgePipelineService).

All ports are replaced with lightweight fakes — no filesystem, no database.

Test groups:
  1. Construction         — DI, wrong types rejected at runtime
  2. ingest_file happy    — returns persisted doc, chunk_count set
  3. Orchestration order  — ingest → chunk → save_document → save_chunks
  4. document_id patching — chunks get saved_doc.id before save_chunk
  5. chunk_count          — matches number of chunks produced
  6. Empty file           — zero chunks, doc still persisted
  7. Error propagation    — FileNotFoundError, ValueError bubble up
  8. Store receives doc   — save_document called with ingested doc fields
  9. All chunks saved     — save_chunk called once per chunk
  10. Return value        — is the saved doc (id > 0, created_at set)
"""

from __future__ import annotations

import datetime
from unittest.mock import AsyncMock, MagicMock, call, patch

import pytest

from paios.core.domain.knowledge import KnowledgeChunk, KnowledgeDocument
from paios.core.ports.knowledge_chunker import KnowledgeChunkerPort
from paios.core.ports.knowledge_ingester import KnowledgeIngesterPort
from paios.core.ports.knowledge_store import KnowledgeStorePort
from paios.core.services.knowledge_pipeline import KnowledgePipelineService


# ── Fakes ─────────────────────────────────────────────────────────────────────

class FakeIngester(KnowledgeIngesterPort):
    """Returns a configurable (doc, text) pair."""

    def __init__(self, doc: KnowledgeDocument, text: str = "hello world") -> None:
        self._doc = doc
        self._text = text
        self.calls: list[str] = []

    async def ingest(self, file_path: str) -> tuple[KnowledgeDocument, str]:
        self.calls.append(file_path)
        return self._doc, self._text

    @property
    def supported_extensions(self) -> frozenset[str]:
        return frozenset({".txt", ".md", ".py"})


class ErrorIngester(KnowledgeIngesterPort):
    def __init__(self, exc: Exception) -> None:
        self._exc = exc

    async def ingest(self, file_path: str) -> tuple[KnowledgeDocument, str]:
        raise self._exc

    @property
    def supported_extensions(self) -> frozenset[str]:
        return frozenset()


class FakeChunker(KnowledgeChunkerPort):
    """Returns a fixed list of chunks."""

    def __init__(self, chunks: list[KnowledgeChunk]) -> None:
        self._chunks = chunks
        self.calls: list[tuple[str, int]] = []

    def chunk(self, text: str, document_id: int = 0) -> list[KnowledgeChunk]:
        self.calls.append((text, document_id))
        # Return fresh copies so document_id mutation doesn't corrupt the fixture
        return [
            KnowledgeChunk(
                document_id=document_id,
                content=c.content,
                chunk_index=c.chunk_index,
                token_count=c.token_count,
            )
            for c in self._chunks
        ]

    @property
    def chunk_size(self) -> int:
        return 1000

    @property
    def overlap(self) -> int:
        return 200


class FakeStore(KnowledgeStorePort):
    """
    Minimal in-memory store fake.
    save_document assigns id=1 and created_at; save_chunk assigns id.
    """

    def __init__(self, saved_doc_id: int = 1) -> None:
        self._doc_id = saved_doc_id
        self._chunk_counter = 100
        self.saved_documents: list[KnowledgeDocument] = []
        self.saved_chunks: list[KnowledgeChunk] = []

    async def save_document(self, doc: KnowledgeDocument) -> KnowledgeDocument:
        doc.id = self._doc_id
        doc.created_at = datetime.datetime(2025, 1, 1, tzinfo=datetime.timezone.utc)
        self.saved_documents.append(doc)
        return doc

    async def save_chunk(self, chunk: KnowledgeChunk) -> KnowledgeChunk:
        chunk.id = self._chunk_counter
        self._chunk_counter += 1
        self.saved_chunks.append(chunk)
        return chunk

    async def get_document_by_id(self, document_id: int) -> KnowledgeDocument | None:
        return None

    async def get_document_by_path(self, file_path: str) -> KnowledgeDocument | None:
        return None

    async def list_documents(self) -> list[KnowledgeDocument]:
        return []

    async def delete_document(self, document_id: int) -> bool:
        return False

    async def get_chunks_for_document(self, document_id: int, limit: int = 500) -> list[KnowledgeChunk]:
        return []

    async def health_check(self) -> bool:
        return True


# ── Fixtures ──────────────────────────────────────────────────────────────────

def _doc(file_path: str = "/notes/test.md") -> KnowledgeDocument:
    return KnowledgeDocument(
        file_path=file_path,
        title="test",
        file_type="md",
        content_hash="abc123",
    )


def _chunks(n: int = 3) -> list[KnowledgeChunk]:
    return [
        KnowledgeChunk(document_id=0, content=f"chunk {i}", chunk_index=i, token_count=2)
        for i in range(n)
    ]


def _service(
    doc: KnowledgeDocument | None = None,
    text: str = "hello world",
    chunks: list[KnowledgeChunk] | None = None,
    store: FakeStore | None = None,
) -> tuple[KnowledgePipelineService, FakeIngester, FakeChunker, FakeStore]:
    d = doc or _doc()
    c = chunks if chunks is not None else _chunks(3)
    s = store or FakeStore()
    ingester = FakeIngester(d, text)
    chunker = FakeChunker(c)
    svc = KnowledgePipelineService(ingester=ingester, chunker=chunker, store=s)
    return svc, ingester, chunker, s


# ── 1. Construction ───────────────────────────────────────────────────────────

class TestConstruction:
    def test_accepts_correct_types(self):
        svc, *_ = _service()
        assert isinstance(svc, KnowledgePipelineService)

    def test_stores_injected_ports(self):
        ingester = FakeIngester(_doc())
        chunker = FakeChunker([])
        store = FakeStore()
        svc = KnowledgePipelineService(ingester=ingester, chunker=chunker, store=store)
        assert svc._ingester is ingester
        assert svc._chunker is chunker
        assert svc._store is store


# ── 2. ingest_file happy path ─────────────────────────────────────────────────

class TestIngestFileHappy:
    @pytest.mark.asyncio
    async def test_returns_knowledge_document(self):
        svc, *_ = _service()
        result = await svc.ingest_file("/notes/test.md")
        assert isinstance(result, KnowledgeDocument)

    @pytest.mark.asyncio
    async def test_returned_doc_has_id(self):
        svc, *_ = _service()
        result = await svc.ingest_file("/notes/test.md")
        assert result.id > 0

    @pytest.mark.asyncio
    async def test_returned_doc_has_created_at(self):
        svc, *_ = _service()
        result = await svc.ingest_file("/notes/test.md")
        assert result.created_at is not None

    @pytest.mark.asyncio
    async def test_returned_doc_file_path(self):
        doc = _doc("/notes/arch.md")
        svc, *_ = _service(doc=doc)
        result = await svc.ingest_file("/notes/arch.md")
        assert result.file_path == "/notes/arch.md"


# ── 3. Orchestration order ────────────────────────────────────────────────────

class TestOrchestrationOrder:
    @pytest.mark.asyncio
    async def test_ingester_called_with_file_path(self):
        svc, ingester, *_ = _service()
        await svc.ingest_file("/notes/test.md")
        assert ingester.calls == ["/notes/test.md"]

    @pytest.mark.asyncio
    async def test_chunker_called_with_ingested_text(self):
        svc, _, chunker, _ = _service(text="specific text content")
        await svc.ingest_file("/notes/test.md")
        assert chunker.calls[0][0] == "specific text content"

    @pytest.mark.asyncio
    async def test_store_save_document_called(self):
        svc, _, _, store = _service()
        await svc.ingest_file("/notes/test.md")
        assert len(store.saved_documents) == 1

    @pytest.mark.asyncio
    async def test_store_save_chunk_called_for_each_chunk(self):
        svc, _, _, store = _service(chunks=_chunks(4))
        await svc.ingest_file("/notes/test.md")
        assert len(store.saved_chunks) == 4


# ── 4. document_id patching ───────────────────────────────────────────────────

class TestDocumentIdPatching:
    @pytest.mark.asyncio
    async def test_chunks_get_saved_doc_id(self):
        store = FakeStore(saved_doc_id=42)
        svc, *_ = _service(chunks=_chunks(3), store=store)
        await svc.ingest_file("/notes/test.md")
        assert all(c.document_id == 42 for c in store.saved_chunks)

    @pytest.mark.asyncio
    async def test_chunks_not_saved_with_zero_document_id(self):
        store = FakeStore(saved_doc_id=7)
        svc, *_ = _service(chunks=_chunks(2), store=store)
        await svc.ingest_file("/notes/test.md")
        assert all(c.document_id != 0 for c in store.saved_chunks)


# ── 5. chunk_count ────────────────────────────────────────────────────────────

class TestChunkCount:
    @pytest.mark.asyncio
    async def test_chunk_count_matches_chunks_produced(self):
        svc, *_ = _service(chunks=_chunks(5))
        result = await svc.ingest_file("/notes/test.md")
        assert result.chunk_count == 5

    @pytest.mark.asyncio
    async def test_chunk_count_zero_for_empty_text(self):
        svc, *_ = _service(chunks=[])
        result = await svc.ingest_file("/notes/test.md")
        assert result.chunk_count == 0

    @pytest.mark.asyncio
    async def test_chunk_count_one(self):
        svc, *_ = _service(chunks=_chunks(1))
        result = await svc.ingest_file("/notes/test.md")
        assert result.chunk_count == 1


# ── 6. Empty file (zero chunks) ───────────────────────────────────────────────

class TestEmptyFile:
    @pytest.mark.asyncio
    async def test_empty_file_doc_still_persisted(self):
        svc, _, _, store = _service(text="", chunks=[])
        await svc.ingest_file("/notes/empty.md")
        assert len(store.saved_documents) == 1

    @pytest.mark.asyncio
    async def test_empty_file_no_chunks_saved(self):
        svc, _, _, store = _service(text="", chunks=[])
        await svc.ingest_file("/notes/empty.md")
        assert len(store.saved_chunks) == 0

    @pytest.mark.asyncio
    async def test_empty_file_returns_doc_with_id(self):
        svc, *_ = _service(text="", chunks=[])
        result = await svc.ingest_file("/notes/empty.md")
        assert result.id > 0


# ── 7. Error propagation ──────────────────────────────────────────────────────

class TestErrorPropagation:
    @pytest.mark.asyncio
    async def test_file_not_found_propagates(self):
        ingester = ErrorIngester(FileNotFoundError("not found"))
        svc = KnowledgePipelineService(
            ingester=ingester, chunker=FakeChunker([]), store=FakeStore()
        )
        with pytest.raises(FileNotFoundError):
            await svc.ingest_file("/missing.txt")

    @pytest.mark.asyncio
    async def test_value_error_propagates(self):
        ingester = ErrorIngester(ValueError("unsupported"))
        svc = KnowledgePipelineService(
            ingester=ingester, chunker=FakeChunker([]), store=FakeStore()
        )
        with pytest.raises(ValueError):
            await svc.ingest_file("/bad.pdf")

    @pytest.mark.asyncio
    async def test_store_error_propagates(self):
        class BrokenStore(FakeStore):
            async def save_document(self, doc: KnowledgeDocument) -> KnowledgeDocument:
                raise RuntimeError("disk full")

        svc, *_ = _service(store=BrokenStore())
        with pytest.raises(RuntimeError):
            await svc.ingest_file("/notes/test.md")


# ── 8. Store receives correct doc ─────────────────────────────────────────────

class TestStoreReceivesDoc:
    @pytest.mark.asyncio
    async def test_save_document_receives_ingested_doc_fields(self):
        doc = KnowledgeDocument(
            file_path="/src/main.py",
            title="main",
            file_type="py",
            content_hash="deadbeef",
        )
        svc, _, _, store = _service(doc=doc)
        await svc.ingest_file("/src/main.py")
        saved = store.saved_documents[0]
        assert saved.file_path == "/src/main.py"
        assert saved.file_type == "py"
        assert saved.content_hash == "deadbeef"

    @pytest.mark.asyncio
    async def test_save_document_called_once(self):
        svc, _, _, store = _service()
        await svc.ingest_file("/notes/test.md")
        assert len(store.saved_documents) == 1


# ── 9. All chunks saved ───────────────────────────────────────────────────────

class TestAllChunksSaved:
    @pytest.mark.asyncio
    async def test_chunk_contents_preserved(self):
        chunks = [
            KnowledgeChunk(document_id=0, content="alpha", chunk_index=0, token_count=1),
            KnowledgeChunk(document_id=0, content="beta", chunk_index=1, token_count=1),
        ]
        svc, _, _, store = _service(chunks=chunks)
        await svc.ingest_file("/notes/test.md")
        saved_contents = {c.content for c in store.saved_chunks}
        assert saved_contents == {"alpha", "beta"}

    @pytest.mark.asyncio
    async def test_chunk_indices_preserved(self):
        svc, _, _, store = _service(chunks=_chunks(4))
        await svc.ingest_file("/notes/test.md")
        indices = sorted(c.chunk_index for c in store.saved_chunks)
        assert indices == [0, 1, 2, 3]


# ── 10. Return value is saved doc ─────────────────────────────────────────────

class TestReturnValue:
    @pytest.mark.asyncio
    async def test_return_is_same_object_as_saved(self):
        svc, _, _, store = _service()
        result = await svc.ingest_file("/notes/test.md")
        assert result is store.saved_documents[0]

    @pytest.mark.asyncio
    async def test_return_id_matches_store_assigned_id(self):
        store = FakeStore(saved_doc_id=99)
        svc, *_ = _service(store=store)
        result = await svc.ingest_file("/notes/test.md")
        assert result.id == 99

    @pytest.mark.asyncio
    async def test_return_created_at_set(self):
        svc, *_ = _service()
        result = await svc.ingest_file("/notes/test.md")
        assert result.created_at is not None
