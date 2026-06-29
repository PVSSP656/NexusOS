"""
adapters/memory/factory.py — Memory adapter factory.

The only place in the codebase that decides which concrete MemoryPort
implementation to instantiate and how to configure it. All other code
calls get_memory_adapter() and receives the abstract MemoryPort interface.

Mirrors the pattern established in adapters/llm/factory.py:
    - Single public factory function.
    - Reads configuration from get_settings().
    - Local import of the concrete class so the SQLAlchemy dependency
      stays isolated to this file and adapters/memory/.
    - Returns the abstract port type; callers never see the concrete class.

The factory also calls ``await adapter.initialise()`` before returning,
so the caller always receives a ready-to-use adapter with the schema
already created. This means application startup (cli/app.py) and
integration tests only need::

    memory = await get_memory_adapter()
    saved = await memory.save_entry(entry)

without a separate initialisation step.

Usage::

    from paios.adapters.memory.factory import get_memory_adapter

    memory = await get_memory_adapter()          # production: uses settings DB path
    memory = await get_memory_adapter(url="...") # tests: pass :memory: URL directly
"""

from __future__ import annotations

from paios.core.ports.memory import MemoryPort


async def get_memory_adapter(url: str | None = None) -> MemoryPort:
    """
    Build, initialise, and return the configured memory adapter.

    If ``url`` is provided it overrides the settings-derived path —
    useful in unit tests that pass ``"sqlite+aiosqlite:///:memory:"``.
    If ``url`` is None, the adapter is configured from
    ``get_settings().paths.database_path``.

    Args:
        url: Optional SQLAlchemy async database URL. If None, the
             production path from settings is used.

    Returns:
        A fully initialised MemoryPort instance with the schema
        created (create_all is idempotent — safe on every startup).

    Raises:
        RuntimeError: If schema creation fails (disk full, permissions
                      error, etc.) — propagated from the adapter.
    """
    # Local import: keeps SQLAlchemy import isolated to adapters/memory/
    from paios.adapters.memory.sqlite_memory import SQLiteMemoryAdapter

    if url is None:
        from paios.config.settings import get_settings
        cfg = get_settings()
        # Ensure the data directory exists before SQLite tries to create the file.
        cfg.paths.ensure_dirs()
        db_path = cfg.paths.database_path
        url = f"sqlite+aiosqlite:///{db_path}"

    adapter = SQLiteMemoryAdapter(database_url=url)
    await adapter.initialise()
    return adapter
