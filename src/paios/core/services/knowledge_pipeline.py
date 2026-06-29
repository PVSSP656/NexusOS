"""
core/services/knowledge_pipeline.py — Knowledge ingestion pipeline service.

Orchestrates the full write path of the knowledge subsystem:
  1. Ingest a file       (KnowledgeIngesterPort)
  2. Chunk the text      (KnowledgeChunkerPort)
  3. Persist the doc     (KnowledgeStorePort)
  4. Persist all chunks  (KnowledgeStorePort)
  5. Return the stored KnowledgeDocument

This is a pure domain service: no I/O, no framework dependencies, no
direct imports of adapters.  All dependencies are injected via the
constructor so the service is fully testable with fakes.

Design decisions:
  - If the file was previously ingested (same file_path exists in the
    store), the service re-ingests unconditionally.  De-duplication based
    on content_hash can be added later without changing the interface.
  - Chunks are saved sequentially (not concurrently) to preserve
    chunk_index ordering and simplify error handling in Phase 6.
  - The returned KnowledgeDocument is the persisted object (id > 0,
    created_at set by the adapter).
  - chunk_count on the returned document reflects the number of chunks
    saved in this call; it is not re-read from the store.
"""

from __future__ import annotations

from paios.core.domain.knowledge import KnowledgeDocument
from paios.core.ports.knowledge_chunker import KnowledgeChunkerPort
from paios.core.ports.knowledge_ingester import KnowledgeIngesterPort
from paios.core.ports.knowledge_store import KnowledgeStorePort


class KnowledgePipelineService:
    """
    Orchestrates file ingestion, chunking, and persistence.

    Args:
        ingester: Port for reading files and producing KnowledgeDocument + text.
        chunker:  Port for splitting text into KnowledgeChunk objects.
        store:    Port for persisting documents and chunks.
    """

    def __init__(
        self,
        ingester: KnowledgeIngesterPort,
        chunker: KnowledgeChunkerPort,
        store: KnowledgeStorePort,
    ) -> None:
        self._ingester = ingester
        self._chunker = chunker
        self._store = store

    async def ingest_file(self, file_path: str) -> KnowledgeDocument:
        """
        Ingest, chunk, and persist *file_path*.

        Args:
            file_path: Path to the source file.  Passed directly to the
                       ingester; validation is the ingester's responsibility.

        Returns:
            The persisted KnowledgeDocument with id, created_at, and
            chunk_count populated.

        Raises:
            FileNotFoundError: Propagated from the ingester.
            ValueError:        Propagated from the ingester (unsupported type).
        """
        # 1. Ingest
        doc, text = await self._ingester.ingest(file_path)

        # 2. Chunk
        chunks = self._chunker.chunk(text, document_id=0)

        # 3. Persist document
        saved_doc = await self._store.save_document(doc)

        # 4. Persist chunks (attach real document_id now that doc is saved)
        for chunk in chunks:
            chunk.document_id = saved_doc.id
            await self._store.save_chunk(chunk)

        # 5. Return document with accurate chunk_count
        saved_doc.chunk_count = len(chunks)
        return saved_doc
