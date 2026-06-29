"""
adapters/chunker/sliding_window_chunker.py — Sliding-window text chunker.

Implements KnowledgeChunkerPort with a simple, deterministic character-based
sliding window algorithm:

  - Splits text at whitespace boundaries to avoid cutting mid-word.
  - chunk_size: maximum characters per chunk (default 1000).
  - overlap:    characters of overlap between consecutive chunks (default 200).
  - token_count: approximated as len(content.split()) (whitespace word count).

Algorithm:
  1. If text is empty/whitespace → return [].
  2. Find the nearest whitespace boundary at or before position chunk_size.
  3. Slice up to that boundary → chunk content.
  4. Advance start by (chunk_size - overlap), again snapping to a boundary.
  5. Repeat until text is exhausted.
  6. Last chunk contains whatever remains (may be shorter than chunk_size).

Design decisions:
  - Character-based boundaries keep the algorithm stdlib-only (no tiktoken).
  - Snapping to whitespace avoids splitting tokens mid-word.
  - overlap < chunk_size is enforced in __init__ to prevent infinite loops.
  - chunk() is synchronous: pure text → list transform, no I/O needed.
  - metadata dict is left empty (callers may add source info after the fact).
"""

from __future__ import annotations

from paios.core.domain.knowledge import KnowledgeChunk
from paios.core.ports.knowledge_chunker import KnowledgeChunkerPort

_DEFAULT_CHUNK_SIZE = 1000
_DEFAULT_OVERLAP = 200


class SlidingWindowChunkerAdapter(KnowledgeChunkerPort):
    """
    Character-based sliding-window chunker with configurable size and overlap.
    """

    def __init__(
        self,
        chunk_size: int = _DEFAULT_CHUNK_SIZE,
        overlap: int = _DEFAULT_OVERLAP,
    ) -> None:
        if chunk_size < 1:
            raise ValueError(f"chunk_size must be >= 1, got {chunk_size}")
        if overlap < 0:
            raise ValueError(f"overlap must be >= 0, got {overlap}")
        if overlap >= chunk_size:
            raise ValueError(
                f"overlap ({overlap}) must be < chunk_size ({chunk_size})"
            )
        self._chunk_size = chunk_size
        self._overlap = overlap

    # ── Port properties ───────────────────────────────────────────────────

    @property
    def chunk_size(self) -> int:
        return self._chunk_size

    @property
    def overlap(self) -> int:
        return self._overlap

    # ── Core method ───────────────────────────────────────────────────────

    def chunk(
        self,
        text: str,
        document_id: int = 0,
    ) -> list[KnowledgeChunk]:
        if not text or not text.strip():
            return []

        chunks: list[KnowledgeChunk] = []
        start = 0
        step = self._chunk_size - self._overlap

        while start < len(text):
            end = start + self._chunk_size

            if end < len(text):
                # Snap end back to the nearest whitespace boundary
                boundary = text.rfind(" ", start, end)
                if boundary > start:
                    end = boundary

            slice_text = text[start:end].strip()

            if slice_text:
                chunks.append(
                    KnowledgeChunk(
                        document_id=document_id,
                        content=slice_text,
                        chunk_index=len(chunks),
                        token_count=len(slice_text.split()),
                    )
                )

            start += step

        return chunks
