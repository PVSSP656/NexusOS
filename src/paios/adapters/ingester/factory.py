"""
adapters/ingester/factory.py — Ingester factory.
"""

from __future__ import annotations

from paios.core.ports.knowledge_ingester import KnowledgeIngesterPort


def get_ingester() -> KnowledgeIngesterPort:
    """Return a PlainTextIngesterAdapter."""
    from paios.adapters.ingester.plain_text_ingester import PlainTextIngesterAdapter

    return PlainTextIngesterAdapter()