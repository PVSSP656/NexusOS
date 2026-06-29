"""
adapters/knowledge/factory.py — Knowledge adapter factory.

Mirrors adapters/memory/factory.py. Single public factory function;
reads configuration from get_settings(); returns the abstract port type.
"""

from __future__ import annotations

from paios.core.ports.knowledge_store import KnowledgeStorePort


async def get_knowledge_adapter(url: str | None = None) -> KnowledgeStorePort:
    """
    Build, initialise, and return the configured knowledge adapter.

    Args:
        url: Optional SQLAlchemy async database URL. If None, the
             production path from settings is used.

    Returns:
        A fully initialised KnowledgeStorePort instance.
    """
    from paios.adapters.knowledge.sqlite_knowledge import SQLiteKnowledgeAdapter

    if url is None:
        from paios.config.settings import get_settings
        cfg = get_settings()
        cfg.paths.ensure_dirs()
        db_path = cfg.paths.database_path
        url = f"sqlite+aiosqlite:///{db_path}"

    adapter = SQLiteKnowledgeAdapter(database_url=url)
    await adapter.initialise()
    return adapter
