"""
core/ports/knowledge_chunker.py — Abstract interface for text chunking.

Receives plain text (from KnowledgeIngesterPort) and returns an ordered
list of KnowledgeChunk domain objects.

What the chunker does NOT do:
  - Persist chunks
  - Search or embed
  - Generate vectors

Design decisions:
  - document_id is accepted as a parameter (default 0) so callers can
    attach chunks to a persisted document after saving, without the
    chunker knowing about storage.
  - token_count is an approximation (whitespace-split word count).
  - Chunking is deterministic: same text + same config → same chunks.
"""

from __future__ import annotations

from abc import ABC, abstractmethod

from paios.core.domain.knowledge import KnowledgeChunk


class KnowledgeChunkerPort(ABC):
    """
    Abstract interface for splitting extracted text into KnowledgeChunk objects.

    Implementor contract:
        - chunk() is pure and deterministic: no I/O, no randomness.
        - Returned chunks are ordered by chunk_index (0-based, contiguous).
        - Each chunk's content is non-empty.
        - document_id is passed through unchanged to every chunk.
        - token_count is populated (approximation is acceptable).
        - Chunks are NOT persisted.
        - Empty text returns an empty list.
    """

    @abstractmethod
    def chunk(
        self,
        text: str,
        document_id: int = 0,
    ) -> list[KnowledgeChunk]:
        """
        Split *text* into an ordered list of KnowledgeChunk objects.

        Args:
            text:        Full extracted text from the ingester.
            document_id: Passed through to every KnowledgeChunk.document_id.
                         Defaults to 0 (not yet persisted).

        Returns:
            Ordered list of KnowledgeChunk objects with:
              - chunk_index  : 0-based, contiguous, ascending
              - content      : non-empty text slice
              - token_count  : approximate token count (>= 1)
              - document_id  : equals the *document_id* argument
              - id           : 0 (not persisted)
              - created_at   : None (not persisted)
            Empty list if *text* is empty or whitespace-only.
        """
        ...

    @property
    @abstractmethod
    def chunk_size(self) -> int:
        """Maximum number of characters per chunk."""
        ...

    @property
    @abstractmethod
    def overlap(self) -> int:
        """Number of characters shared between consecutive chunks."""
        ...
