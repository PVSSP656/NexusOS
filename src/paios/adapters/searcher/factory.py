"""
adapters/searcher/factory.py — Knowledge searcher factory.
"""

from __future__ import annotations

from paios.core.ports.knowledge_searcher import KnowledgeSearcherPort


def get_searcher() -> KnowledgeSearcherPort:
    """Return a ready-to-use KnowledgeSearcherPort (BM25)."""
    from paios.adapters.searcher.bm25_searcher import BM25SearcherAdapter
    return BM25SearcherAdapter()
