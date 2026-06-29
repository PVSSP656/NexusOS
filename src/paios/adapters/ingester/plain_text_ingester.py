"""
adapters/ingester/plaintext_ingester.py — Plain-text file ingester.

Reads .md, .txt, and .py files from the filesystem and returns a
(KnowledgeDocument, extracted_text) pair for the knowledge pipeline.

What this ingester does NOT do:
  - Parse PDFs or binary formats (Phase 6+)
  - Chunk text
  - Persist anything

Design decisions:
  - Reads files with UTF-8 encoding; falls back to latin-1 on decode
    error so common encodings don't hard-fail.
  - title defaults to the filename stem.
  - file_type is the lowercase extension without the leading dot.
  - content_hash is left empty (computed by the pipeline service if needed).
"""

from __future__ import annotations

import asyncio
from pathlib import Path

from paios.core.domain.knowledge import KnowledgeDocument
from paios.core.ports.knowledge_ingester import KnowledgeIngesterPort

_SUPPORTED: frozenset[str] = frozenset({".md", ".txt", ".py"})


class PlainTextIngesterAdapter(KnowledgeIngesterPort):
    """
    Ingests plain-text files (.md, .txt, .py) from the local filesystem.

    Implementor contract:
        - Raises FileNotFoundError for missing paths.
        - Raises ValueError for unsupported extensions.
        - Reads asynchronously via asyncio.to_thread to avoid blocking
          the event loop on large files.
    """

    @property
    def supported_extensions(self) -> frozenset[str]:
        return _SUPPORTED

    async def ingest(self, file_path: str) -> tuple[KnowledgeDocument, str]:
        """
        Read *file_path* and return (KnowledgeDocument, text).

        Args:
            file_path: Path to a .md, .txt, or .py file.

        Returns:
            Tuple of an unpersisted KnowledgeDocument and the raw text.

        Raises:
            FileNotFoundError: Path does not exist.
            ValueError:        Extension not in supported_extensions.
        """
        path = Path(file_path)

        if not path.exists():
            raise FileNotFoundError(f"File not found: {file_path}")

        suffix = path.suffix.lower()
        if suffix not in _SUPPORTED:
            raise ValueError(
                f"Unsupported file extension '{suffix}'. "
                f"Supported: {sorted(_SUPPORTED)}"
            )

        text = await asyncio.to_thread(self._read, path)

        doc = KnowledgeDocument(
            file_path=str(path),
            title=path.stem,
            file_type=suffix.lstrip("."),
        )
        return doc, text

    # ── Private ───────────────────────────────────────────────────────────

    @staticmethod
    def _read(path: Path) -> str:
        """Read a file as UTF-8, falling back to latin-1."""
        try:
            return path.read_text(encoding="utf-8")
        except UnicodeDecodeError:
            return path.read_text(encoding="latin-1")
