"""
agents/knowledge_agent.py — KnowledgeAgent (Phase 5).

Single responsibility:
    Answer questions by searching the local knowledge base (BM25),
    presenting relevant chunks as context, and — when an LLM is available —
    synthesising a grounded answer from those chunks.

Explicitly NOT in scope (Phase 6+):
    - Vector embeddings
    - ChromaDB
    - Dense or hybrid retrieval
    - File ingestion (delegated to KnowledgePipelineService)

Architecture note:
    KnowledgeAgent inherits from BaseAgent and depends only on:
        - KnowledgePipelineService  (write path: ingest a file on demand)
        - KnowledgeStorePort        (read path: list documents, fetch chunks)
        - KnowledgeSearcherPort     (BM25 search over fetched chunks)
        - LLMProvider               (inherited via BaseAgent)
        - MemoryPort                (optional, inherited via BaseAgent)

    All dependencies are constructor-injected. No concrete adapters are
    imported here.

Dispatch logic:
    The agent inspects ``user_text`` for two commands:

    ``ingest <path>``
        Calls KnowledgePipelineService.ingest_file() and confirms success.

    anything else
        1. Fetches all chunks from the store (capped by _MAX_CHUNKS).
        2. BM25-searches them for the query.
        3. If results found AND an LLM is available: synthesises an answer.
        4. If no LLM: returns the top-k chunk snippets as plain text.
        5. If no results: reports that the knowledge base has no match.

Error handling:
    - FileNotFoundError / ValueError from ingest_file propagate as a
      failed AgentResponse (BaseAgent.run() wraps them).
    - Empty knowledge base → graceful "nothing indexed" reply.
    - LLM errors from synthesis propagate as infrastructure errors.
"""

from __future__ import annotations

from paios.agents.base import BaseAgent
from paios.core.domain.agent import AgentResponse
from paios.core.domain.knowledge import KnowledgeChunk
from paios.core.ports.knowledge_searcher import KnowledgeSearcherPort
from paios.core.ports.knowledge_store import KnowledgeStorePort
from paios.core.ports.llm_provider import LLMProvider, Message
from paios.core.ports.memory import MemoryPort
from paios.core.services.knowledge_pipeline import KnowledgePipelineService
from paios.observability.logger import get_logger

log = get_logger(__name__)

# ── Constants ─────────────────────────────────────────────────────────────────

_TOP_K = 5          # Number of BM25 results to surface / feed to LLM
_MAX_CHUNKS = 2000  # Guard against loading an enormous knowledge base
_SNIPPET_LEN = 300  # Character cap per chunk in non-LLM mode

# ── System prompt ─────────────────────────────────────────────────────────────

_SYSTEM_PROMPT = """\
You are the Knowledge component of PAIOS — a Personal AI Operating System.
You have been given a set of text excerpts retrieved from the user's local
knowledge base. Use ONLY these excerpts to answer the question.

Rules:
1. Ground every claim in the provided excerpts.
2. If the excerpts do not contain enough information, say so clearly.
3. Do not speculate beyond what the excerpts state.
4. Be concise — prefer a focused paragraph over a long list.
5. If multiple excerpts are relevant, synthesise them naturally.
"""


class KnowledgeAgent(BaseAgent):
    """
    Searches the local knowledge base and synthesises answers.

    Supports two operations:

    Ingest:
        ``ingest <file_path>`` — indexes a file via KnowledgePipelineService.

    Search (default):
        BM25-retrieves the most relevant chunks and either synthesises an
        answer with the LLM or returns chunk snippets directly.

    Args:
        provider:  LLM backend (inherited from BaseAgent).
        pipeline:  Write path — ingests and chunks new files.
        store:     Read path — fetches all chunks for BM25 search.
        searcher:  BM25 search over in-memory chunk lists.
        memory:    Optional MemoryPort (inherited from BaseAgent).
    """

    def __init__(
        self,
        provider: LLMProvider,
        pipeline: KnowledgePipelineService,
        store: KnowledgeStorePort,
        searcher: KnowledgeSearcherPort,
        memory: MemoryPort | None = None,
    ) -> None:
        super().__init__(provider=provider, memory=memory)
        self._pipeline = pipeline
        self._store = store
        self._searcher = searcher

    # ── Identity ──────────────────────────────────────────────────────────

    @property
    def name(self) -> str:
        return "knowledge_agent"

    @property
    def description(self) -> str:
        return "Searches the local knowledge base and synthesises grounded answers."

    @property
    def system_prompt(self) -> str:
        return _SYSTEM_PROMPT

    # ── AgentPort implementation ──────────────────────────────────────────

    async def _execute(
        self,
        user_text: str,
        history: list[Message],
        system: str,
    ) -> AgentResponse:
        """
        Route to ingest or search based on ``user_text``.

        ``ingest <path>`` triggers file ingestion.
        Everything else triggers BM25 search + optional LLM synthesis.
        """
        stripped = user_text.strip()

        if stripped.lower().startswith("ingest") and (
            stripped.lower() == "ingest" or stripped[6:7] == " "
        ):
            file_path = stripped[6:].strip()
            return await self._handle_ingest(file_path)

        return await self._handle_search(stripped, system)

    # ── Private: ingest ───────────────────────────────────────────────────

    async def _handle_ingest(self, file_path: str) -> AgentResponse:
        """Ingest a file via the pipeline service and confirm."""
        if not file_path:
            return AgentResponse(
                content="Please provide a file path: ingest <path>",
                agent_name=self.name,
                success=False,
                error="No file path provided.",
            )

        log.info("knowledge_agent_ingest_start", agent=self.name, file_path=file_path)

        doc = await self._pipeline.ingest_file(file_path)

        log.info(
            "knowledge_agent_ingest_complete",
            agent=self.name,
            doc_id=doc.id,
            chunk_count=doc.chunk_count,
        )

        return AgentResponse(
            content=(
                f"Ingested '{doc.title or file_path}' successfully. "
                f"{doc.chunk_count} chunk(s) indexed (document id={doc.id})."
            ),
            agent_name=self.name,
            success=True,
        )

    # ── Private: search ───────────────────────────────────────────────────

    async def _handle_search(self, query: str, system: str) -> AgentResponse:
        """BM25-search the knowledge base and return a synthesised answer."""
        if not query:
            return AgentResponse(
                content="Please ask a question to search the knowledge base.",
                agent_name=self.name,
                success=False,
                error="Empty query.",
            )

        # 1. Load all chunks (capped)
        all_chunks = await self._load_all_chunks()

        if not all_chunks:
            return AgentResponse(
                content=(
                    "The knowledge base is empty. "
                    "Use 'ingest <path>' to index a file first."
                ),
                agent_name=self.name,
                success=True,
            )

        # 2. BM25 search
        results = self._searcher.search(query, all_chunks, top_k=_TOP_K)

        if not results:
            return AgentResponse(
                content=f"No results found for: '{query}'.",
                agent_name=self.name,
                success=True,
            )

        log.info(
            "knowledge_agent_search",
            agent=self.name,
            query_preview=query[:80],
            result_count=len(results),
            top_score=round(results[0].score, 4),
        )

        # 3. Try LLM synthesis; fall back to snippet mode
        try:
            return await self._synthesise(query, results, system)
        except (ConnectionError, TimeoutError):
            raise  # infrastructure errors propagate
        except Exception as exc:
            log.warning(
                "knowledge_agent_synthesis_fallback",
                agent=self.name,
                error=str(exc),
            )
            return self._snippet_response(query, results)

    async def _load_all_chunks(self) -> list[KnowledgeChunk]:
        """Fetch chunks for every document in the store (capped at _MAX_CHUNKS)."""
        documents = await self._store.list_documents()
        chunks: list[KnowledgeChunk] = []
        for doc in documents:
            if len(chunks) >= _MAX_CHUNKS:
                break
            remaining = _MAX_CHUNKS - len(chunks)
            doc_chunks = await self._store.get_chunks_for_document(
                doc.id, limit=remaining
            )
            chunks.extend(doc_chunks)
        return chunks

    async def _synthesise(
        self,
        query: str,
        results: list,
        system: str,
    ) -> AgentResponse:
        """Ask the LLM to answer ``query`` using the retrieved chunks."""
        context = "\n\n".join(
            f"[Excerpt {r.rank}]\n{r.chunk.content}" for r in results
        )
        prompt = (
            f"Excerpts from the knowledge base:\n\n{context}\n\n"
            f"Question: {query}"
        )

        messages = [Message(role="user", content=prompt)]
        llm_response = await self._call_llm(messages=messages, system=system)

        return AgentResponse(
            content=llm_response.content,
            agent_name=self.name,
            success=True,
            model=llm_response.model,
            prompt_tokens=llm_response.prompt_tokens,
            completion_tokens=llm_response.completion_tokens,
            latency_ms=llm_response.latency_ms,
        )

    def _snippet_response(self, query: str, results: list) -> AgentResponse:
        """Return top-k chunk snippets as plain text (no LLM required)."""
        lines = [f"Top {len(results)} result(s) for '{query}':\n"]
        for r in results:
            snippet = r.chunk.content[:_SNIPPET_LEN].replace("\n", " ")
            if len(r.chunk.content) > _SNIPPET_LEN:
                snippet += "…"
            lines.append(f"[{r.rank}] (score={r.score:.4f}) {snippet}")
        return AgentResponse(
            content="\n".join(lines),
            agent_name=self.name,
            success=True,
        )
