"""
adapters/knowledge/models.py — SQLAlchemy ORM table definitions for the knowledge base.

Tables defined here:
    knowledge_documents — one row per indexed source file
    knowledge_chunks    — one row per text chunk extracted from a document

Design decisions:
    - Mirrors adapters/memory/models.py patterns: DeclarativeBase, mapped_column,
      JSON for metadata, DateTime(timezone=True) for UTC datetimes.
    - knowledge_documents.file_path has a UNIQUE constraint — one row per path.
    - knowledge_chunks.document_id is a FK to knowledge_documents.id with
      CASCADE DELETE so delete_document() can remove the parent row and all
      child chunks in one operation.
    - No relationship() declarations; the adapter uses explicit queries.
    - Base is exported so SQLiteKnowledgeAdapter can call create_all on startup.

No business logic lives here.
"""

from __future__ import annotations

import datetime

from sqlalchemy import (
    DATE,
    JSON,
    DateTime,
    ForeignKey,
    Index,
    Integer,
    String,
    Text,
    UniqueConstraint,
)
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column


class Base(DeclarativeBase):
    """Shared declarative base for all PAIOS knowledge ORM models."""


# ── knowledge_documents ───────────────────────────────────────────────────────


class KnowledgeDocumentRow(Base):
    """
    ORM mapping for the ``knowledge_documents`` table.

    Columns:
        id            Primary key, auto-assigned by SQLite.
        file_path     Absolute or normalised path; UNIQUE.
        title         Human-readable display name.
        file_type     Format string: "pdf", "md", "txt", "py", …
        content_hash  SHA-256 hex digest of the file bytes.
        chunk_count   Denormalised count of associated chunks.
        created_at    UTC datetime of first INSERT.
        indexed_at    UTC datetime of last completed indexing run; nullable.
        metadata_json JSON blob for type-specific extra fields.
    """

    __tablename__ = "knowledge_documents"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    file_path: Mapped[str] = mapped_column(String(1024), nullable=False)
    title: Mapped[str] = mapped_column(String(512), nullable=False, default="")
    file_type: Mapped[str] = mapped_column(String(32), nullable=False, default="")
    content_hash: Mapped[str] = mapped_column(String(64), nullable=False, default="")
    chunk_count: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    created_at: Mapped[datetime.datetime] = mapped_column(
        DateTime(timezone=True), nullable=False
    )
    indexed_at: Mapped[datetime.datetime | None] = mapped_column(
        DateTime(timezone=True), nullable=True
    )
    metadata_json: Mapped[dict] = mapped_column(JSON, nullable=False, default=dict)

    __table_args__ = (
        UniqueConstraint("file_path", name="uq_knowledge_documents_file_path"),
        Index("ix_knowledge_documents_file_path", "file_path"),
        Index("ix_knowledge_documents_created_at", "created_at"),
    )

    def __repr__(self) -> str:
        return (
            f"KnowledgeDocumentRow(id={self.id}, title={self.title!r}, "
            f"file_type={self.file_type!r}, chunks={self.chunk_count})"
        )


# ── knowledge_chunks ──────────────────────────────────────────────────────────


class KnowledgeChunkRow(Base):
    """
    ORM mapping for the ``knowledge_chunks`` table.

    Columns:
        id            Primary key, auto-assigned by SQLite.
        document_id   FK to knowledge_documents.id; CASCADE DELETE.
        content       Raw text of this chunk.
        chunk_index   Zero-based position within the parent document.
        token_count   Approximate token count; 0 if not computed.
        created_at    UTC datetime of first INSERT.
        metadata_json JSON blob for extra fields (page number, heading, …).
    """

    __tablename__ = "knowledge_chunks"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    document_id: Mapped[int] = mapped_column(
        Integer,
        ForeignKey("knowledge_documents.id", ondelete="CASCADE"),
        nullable=False,
    )
    content: Mapped[str] = mapped_column(Text, nullable=False)
    chunk_index: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    token_count: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    created_at: Mapped[datetime.datetime] = mapped_column(
        DateTime(timezone=True), nullable=False
    )
    metadata_json: Mapped[dict] = mapped_column(JSON, nullable=False, default=dict)

    __table_args__ = (
        Index("ix_knowledge_chunks_document_id", "document_id"),
        Index("ix_knowledge_chunks_chunk_index", "chunk_index"),
    )

    def __repr__(self) -> str:
        preview = self.content[:40].replace("\n", " ")
        return (
            f"KnowledgeChunkRow(id={self.id}, doc={self.document_id}, "
            f"idx={self.chunk_index}, preview={preview!r})"
        )
