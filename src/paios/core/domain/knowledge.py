"""
core/domain/knowledge.py — Knowledge base domain models.

Pure data classes with zero I/O and zero external dependencies.
These form the shared vocabulary between KnowledgeStorePort,
SQLiteKnowledgeAdapter, and any future agent or service that reads
or writes the knowledge base.

Types defined here:
    KnowledgeDocument — a single indexed source file
    KnowledgeChunk    — one chunk of text extracted from a document

Design decisions:
    - All fields use Python built-ins or stdlib types (datetime, str, int).
      No SQLAlchemy, no Pydantic, no external types leak into the domain.
    - ``created_at`` defaults to None so callers that do not control the
      clock can leave it unset; the adapter stamps a UTC timestamp on
      INSERT.
    - ``metadata`` is a plain dict[str, Any] — flexible enough for any
      future type-specific fields without requiring an ALTER TABLE.
    - ``file_type`` is an open string rather than an enum so new formats
      can be added in later phases without touching this file.
    - ``content_hash`` stores a SHA-256 digest of the file's bytes so
      the ingestion pipeline can skip unchanged files without re-reading.
    - ``chunk_count`` is a denormalised counter updated by the adapter
      after all chunks for a document are saved.  It lets callers display
      document metadata without a COUNT(*) join.
    - KnowledgeChunk.chunk_index is zero-based and records the chunk's
      position within its parent document.  The adapter orders chunks by
      this field when returning them.

Usage:
    from paios.core.domain.knowledge import KnowledgeDocument, KnowledgeChunk

    doc = KnowledgeDocument(
        title="PAIOS Phase 0 Architecture",
        file_path="/notes/architecture.md",
        file_type="md",
    )

    chunk = KnowledgeChunk(
        document_id=1,
        chunk_index=0,
        content="PAIOS is a personal AI operating system...",
        token_count=42,
    )
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime
from typing import Any


# ── KnowledgeDocument ─────────────────────────────────────────────────────────

@dataclass
class KnowledgeDocument:
    """
    A single source file that has been (or is being) indexed.

    The adapter assigns ``id`` and ``created_at`` on INSERT; callers
    leave them at their defaults (0 / None).

    Fields:
        file_path:    Absolute or normalised path to the source file.
                      Used as the unique key for de-duplication.
        title:        Human-readable display name.  Defaults to the
                      filename component of file_path if not provided.
        file_type:    Format identifier: ``"pdf"``, ``"md"``, ``"txt"``,
                      ``"py"``.  Open string — new formats are added
                      without modifying this class.
        content_hash: SHA-256 hex digest of the file bytes at ingest
                      time.  Empty string until computed.
        chunk_count:  Number of chunks stored for this document.
                      0 until ingestion is complete.
        created_at:   UTC datetime when this row was first inserted.
                      None until set by the adapter.
        indexed_at:   UTC datetime when the last successful indexing run
                      completed.  None if not yet indexed.
        metadata:     Arbitrary extra fields (serialised as JSON by the
                      adapter).  Not used in core logic.
        id:           Database primary key.  0 until set by the adapter.

    Invariants:
        - file_path must not be empty before persisting.
        - id == 0 means the record has not yet been persisted.
    """

    file_path: str
    title: str = ""
    file_type: str = ""
    content_hash: str = ""
    chunk_count: int = 0
    created_at: datetime | None = None
    indexed_at: datetime | None = None
    metadata: dict[str, Any] = field(default_factory=dict)
    id: int = 0

    @property
    def is_persisted(self) -> bool:
        """True when this document has been written to the database."""
        return self.id > 0

    @property
    def is_indexed(self) -> bool:
        """True when at least one indexing run has completed."""
        return self.indexed_at is not None

    def __repr__(self) -> str:
        return (
            f"KnowledgeDocument(id={self.id}, title={self.title!r}, "
            f"file_type={self.file_type!r}, chunks={self.chunk_count})"
        )


# ── KnowledgeChunk ────────────────────────────────────────────────────────────

@dataclass
class KnowledgeChunk:
    """
    One contiguous piece of text extracted from a KnowledgeDocument.

    Chunks are the retrieval unit for the RAG pipeline (Phase 6).
    The adapter assigns ``id`` and ``created_at`` on INSERT.

    Fields:
        document_id:  Foreign key to the parent KnowledgeDocument.id.
                      Must be set before persisting.
        content:      The raw text of this chunk.  Must not be empty.
        chunk_index:  Zero-based position of this chunk within its
                      parent document.  Used for ordering and display.
        token_count:  Approximate number of tokens in ``content``.
                      0 if not computed.
        created_at:   UTC datetime when this row was first inserted.
                      None until set by the adapter.
        metadata:     Arbitrary extra fields (e.g. page number, heading
                      path).  Serialised as JSON by the adapter.
        id:           Database primary key.  0 until set by the adapter.

    Invariants:
        - document_id must be > 0 before persisting (parent must exist).
        - content must not be empty before persisting.
        - id == 0 means the record has not yet been persisted.
    """

    document_id: int
    content: str
    chunk_index: int = 0
    token_count: int = 0
    created_at: datetime | None = None
    metadata: dict[str, Any] = field(default_factory=dict)
    id: int = 0

    @property
    def is_persisted(self) -> bool:
        """True when this chunk has been written to the database."""
        return self.id > 0

    def __repr__(self) -> str:
        preview = self.content[:40].replace("\n", " ")
        return (
            f"KnowledgeChunk(id={self.id}, doc={self.document_id}, "
            f"idx={self.chunk_index}, preview={preview!r})"
        )
