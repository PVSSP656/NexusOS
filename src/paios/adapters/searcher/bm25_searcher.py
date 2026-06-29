"""
adapters/searcher/bm25_searcher.py — BM25 keyword search adapter.

Implements KnowledgeSearcherPort using the rank-bm25 library (BM25Plus).

BM25+ is an improved variant of BM25 that assigns a small positive score
to all matching documents, including single-document corpora where standard
BM25Okapi produces zero or negative IDF values.

Tokenisation:
  - Lowercased whitespace split.  Simple and deterministic.
  - Punctuation is stripped from token boundaries so "Python," and
    "Python" are treated as the same term.

Design decisions:
  - BM25 index is rebuilt on each search() call.  This keeps the adapter
    stateless and the API simple; for large corpora a cached index can be
    added later without changing the port.
  - Chunks with BM25 score == 0.0 are excluded (no term overlap with query).
  - top_k=0 returns all matching (score > 0) chunks.
  - The adapter is synchronous: pure in-memory ranking, no I/O.
"""

from __future__ import annotations

import re

from rank_bm25 import BM25Plus

from paios.core.domain.knowledge import KnowledgeChunk
from paios.core.ports.knowledge_searcher import KnowledgeSearchResult, KnowledgeSearcherPort

_TOKEN_RE = re.compile(r"[^\w\s]")


def _tokenize(text: str) -> list[str]:
    """Lowercase, strip punctuation, split on whitespace."""
    cleaned = _TOKEN_RE.sub(" ", text.lower())
    return cleaned.split()


class BM25SearcherAdapter(KnowledgeSearcherPort):
    """
    Keyword searcher backed by BM25Okapi from the rank-bm25 library.

    Stateless: builds the BM25 index fresh on each search() call.
    """

    def search(
        self,
        query: str,
        chunks: list[KnowledgeChunk],
        top_k: int = 5,
    ) -> list[KnowledgeSearchResult]:
        if not query or not query.strip() or not chunks:
            return []

        query_tokens = _tokenize(query)
        if not query_tokens:
            return []

        corpus = [_tokenize(c.content) for c in chunks]
        bm25 = BM25Plus(corpus)
        scores: list[float] = bm25.get_scores(query_tokens).tolist()

        # Pair (chunk, score), filter zero scores, sort DESC
        paired = [
            (chunk, score)
            for chunk, score in zip(chunks, scores)
            if score > 0.0
        ]
        paired.sort(key=lambda x: x[1], reverse=True)

        limit = len(paired) if top_k == 0 else top_k
        results = [
            KnowledgeSearchResult(chunk=chunk, score=score, rank=rank)
            for rank, (chunk, score) in enumerate(paired[:limit], start=1)
        ]
        return results
