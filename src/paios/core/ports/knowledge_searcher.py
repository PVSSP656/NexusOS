"""
core/ports/knowledge_searcher.py — Abstract interface for chunk-level search.

Receives a query string and a list of KnowledgeChunk objects, and returns
ranked results.

What the searcher does NOT do:
  - Generate embeddings or vectors
  - Access any database
  - Modify chunks

Design decisions:
  - search() is pure: takes chunks as input rather than fetching them,
    so the port has zero storage dependencies.
  - Returns KnowledgeSearchResult to carry score alongside the chunk
    without mutating the domain object.
  - top_k limits results; 0 means "return all matches".
  - Empty query or empty corpus returns [].
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass

from paios.core.domain.knowledge import KnowledgeChunk


@dataclass(frozen=True)
class KnowledgeSearchResult:
    """
    A single ranked search result.

    Fields:
        chunk: The matching KnowledgeChunk.
        score: Relevance score (higher = more relevant). Implementation-defined scale.
        rank:  1-based position in the result list (1 = best match).
    """

    chunk: KnowledgeChunk
    score: float
    rank: int


class KnowledgeSearcherPort(ABC):
    """
    Abstract interface for searching over a collection of KnowledgeChunk objects.

    Implementor contract:
        - search() is pure: no I/O, no side effects.
        - Results are ordered by score DESC (highest first).
        - rank is 1-based and contiguous.
        - Empty query → [].
        - Empty chunks → [].
        - top_k=0 → return all matching chunks.
        - Chunks with a score of 0 (no match) are excluded from results.
    """

    @abstractmethod
    def search(
        self,
        query: str,
        chunks: list[KnowledgeChunk],
        top_k: int = 5,
    ) -> list[KnowledgeSearchResult]:
        """
        Search *chunks* for *query* and return ranked results.

        Args:
            query:  The search query string.
            chunks: Corpus of KnowledgeChunk objects to search over.
            top_k:  Maximum number of results to return.
                    0 means return all matching chunks.

        Returns:
            Ordered list of KnowledgeSearchResult (score DESC).
            Empty list if no chunks match, query is empty, or corpus is empty.
        """
        ...
