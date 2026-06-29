"""
core/ports/knowledge_ingester.py — Abstract interface for file ingestion.

Receives a file path and returns a (KnowledgeDocument, extracted_text) pair.
The text is passed downstream to KnowledgeChunkerPort; the document is
persisted by KnowledgeStorePort.

What the ingester does NOT do:
  - Chunk text
  - Persist anything
  - Search or embed

Design decisions:
  - ingest() is async to allow I/O-bound implementations (network, subprocess).
  - Returns a tuple so callers receive both the domain object and raw text
    in a single await, without the ingester needing to know about storage.
  - supported_extensions is a frozenset so callers can guard before calling
    ingest() and avoid surprises from unsupported file types.
  - Raises FileNotFoundError if the path does not exist.
  - Raises ValueError if the file extension is not supported.
"""

from __future__ import annotations

from abc import ABC, abstractmethod

from paios.core.domain.knowledge import KnowledgeDocument


class KnowledgeIngesterPort(ABC):
    """
    Abstract interface for reading a file and producing a KnowledgeDocument
    plus its extracted plain text.

    Implementor contract:
        - ingest() must be async; no blocking I/O on the event loop.
        - The returned KnowledgeDocument must have file_path populated;
          id and created_at are left at their zero/None defaults (not yet
          persisted — the caller persists via KnowledgeStorePort).
        - The returned text string must be non-empty for non-empty files.
        - Raise FileNotFoundError for a missing path.
        - Raise ValueError for an unsupported file extension.
        - supported_extensions must be a non-empty frozenset of lowercase
          dot-prefixed strings (e.g. frozenset({".md", ".txt"})).
    """

    @abstractmethod
    async def ingest(self, file_path: str) -> tuple[KnowledgeDocument, str]:
        """
        Read *file_path* and return a (KnowledgeDocument, extracted_text) pair.

        Args:
            file_path: Absolute or relative path to the file to ingest.

        Returns:
            A tuple of:
              - KnowledgeDocument with file_path populated (id=0, created_at=None).
              - Extracted plain text content of the file.

        Raises:
            FileNotFoundError: If *file_path* does not exist.
            ValueError:        If the file extension is not in supported_extensions.
        """
        ...

    @property
    @abstractmethod
    def supported_extensions(self) -> frozenset[str]:
        """
        Lowercase dot-prefixed file extensions this ingester can handle.

        Example: frozenset({".md", ".txt", ".pdf"})
        """
        ...
