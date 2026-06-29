"""
adapters/chunker/factory.py — Knowledge chunker factory.
"""

from __future__ import annotations

from paios.core.ports.knowledge_chunker import KnowledgeChunkerPort


def get_chunker(
    chunk_size: int = 1000,
    overlap: int = 200,
) -> KnowledgeChunkerPort:
    """Return a configured SlidingWindowChunkerAdapter."""
    from paios.adapters.chunker.sliding_window_chunker import SlidingWindowChunkerAdapter
    return SlidingWindowChunkerAdapter(chunk_size=chunk_size, overlap=overlap)
