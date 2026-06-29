"""
tests/unit/test_memory_factory.py

Unit tests for adapters/memory/factory.py — get_memory_adapter().

These tests verify that the factory:
    - Returns a MemoryPort instance.
    - Returns an initialised (ready to use) adapter.
    - Accepts an explicit URL for in-memory testing.
    - Always returns a different instance per call (no accidental singleton).

All tests use ``sqlite+aiosqlite:///:memory:`` — no filesystem I/O.
The settings-based (no-url) code path is tested separately via an
integration test pattern (skipped here to avoid real filesystem writes
and environment coupling).

Test structure:
    TestGetMemoryAdapterWithUrl     — explicit URL path
    TestGetMemoryAdapterReturnsPort — isinstance check
    TestGetMemoryAdapterIsReady     — health_check passes immediately
    TestGetMemoryAdapterNewInstance — each call returns a distinct object
"""

from __future__ import annotations

import pytest

from paios.adapters.memory.factory import get_memory_adapter
from paios.core.ports.memory import MemoryPort
from paios.core.domain.memory import MemoryEntry

_IN_MEMORY_URL = "sqlite+aiosqlite:///:memory:"


class TestGetMemoryAdapterWithUrl:
    """Factory accepts an explicit database URL."""

    async def test_returns_without_raising(self) -> None:
        adapter = await get_memory_adapter(url=_IN_MEMORY_URL)
        assert adapter is not None

    async def test_returns_memory_port_instance(self) -> None:
        adapter = await get_memory_adapter(url=_IN_MEMORY_URL)
        assert isinstance(adapter, MemoryPort)


class TestGetMemoryAdapterIsReady:
    """The adapter returned by the factory is initialised and usable."""

    async def test_health_check_passes_immediately(self) -> None:
        adapter = await get_memory_adapter(url=_IN_MEMORY_URL)
        assert await adapter.health_check() is True

    async def test_can_save_entry_without_extra_setup(self) -> None:
        adapter = await get_memory_adapter(url=_IN_MEMORY_URL)
        entry = MemoryEntry(entry_type="fact", content="factory test")
        saved = await adapter.save_entry(entry)
        assert saved.id > 0

    async def test_can_get_recent_entries_without_extra_setup(self) -> None:
        adapter = await get_memory_adapter(url=_IN_MEMORY_URL)
        results = await adapter.get_recent_entries()
        assert isinstance(results, list)

    async def test_can_get_study_streak_without_extra_setup(self) -> None:
        adapter = await get_memory_adapter(url=_IN_MEMORY_URL)
        streak = await adapter.get_study_streak()
        assert isinstance(streak, int)
        assert streak >= 0


class TestGetMemoryAdapterNewInstance:
    """Each call to get_memory_adapter returns a distinct object."""

    async def test_two_calls_return_different_objects(self) -> None:
        a1 = await get_memory_adapter(url=_IN_MEMORY_URL)
        a2 = await get_memory_adapter(url=_IN_MEMORY_URL)
        # Different in-memory databases — they do not share state
        assert a1 is not a2

    async def test_two_adapters_do_not_share_state(self) -> None:
        a1 = await get_memory_adapter(url=_IN_MEMORY_URL)
        a2 = await get_memory_adapter(url=_IN_MEMORY_URL)
        await a1.save_entry(MemoryEntry(entry_type="fact", content="only in a1"))
        entries_in_a2 = await a2.get_recent_entries()
        assert len(entries_in_a2) == 0
