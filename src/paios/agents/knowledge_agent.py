"""
agents/knowledge_agent.py — KnowledgeAgent (Phase 8: Knowledge Quality).

Single responsibility:
    Answer questions by searching the local knowledge base (BM25),
    presenting relevant chunks as context, and — when an LLM is available —
    synthesising a grounded answer from those chunks.

Phase 8 additions (over Phase 5):
    1. Conversation-aware retrieval: follow-up questions (e.g. "What math?")
       are expanded using recent conversation history so BM25 receives a
       richer query.
    2. Top-K retrieval is now surfaced as _TOP_K (unchanged value = 5) and
       used consistently.
    3. Grounding: the system prompt and synthesis prompt are tightened so the
       LLM answers ONLY from retrieved excerpts, and says so when they are
       insufficient.
    4. Source attribution: each excerpt heading now shows the document title
       so the user knows where facts come from.

Explicitly NOT in scope (Phase 9+):
    - Vector embeddings
    - ChromaDB / dense retrieval
    - File ingestion changes

Architecture note:
    KnowledgeAgent inherits from BaseAgent and depends only on:
        - KnowledgePipelineService  (write path: ingest a file on demand)
        - KnowledgeStorePort        (read path: list documents, fetch chunks)
        - KnowledgeSearcherPort     (BM25 search over fetched chunks)
        - LLMProvider               (inherited via BaseAgent)
        - MemoryPort                (optional, inherited via BaseAgent)

    All dependencies are constructor-injected. No concrete adapters are
    imported here.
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

# How many recent history messages to use for query expansion.
# 4 = last 2 user+assistant turns — enough context without noise.
_CONTEXT_WINDOW = 4

# Short questions are likely follow-ups; expand them with history.
_SHORT_QUERY_THRESHOLD = 20  # characters

# ── System prompt ─────────────────────────────────────────────────────────────

_SYSTEM_PROMPT = """\
You are the Knowledge component of PAIOS — a Personal AI Operating System.
You answer questions EXCLUSIVELY from the text excerpts provided below.

STRICT RULES — you must follow all of them:
1. Use ONLY the provided excerpts to construct your answer.
2. If the excerpts do not contain enough information to answer, reply with
   exactly: "The knowledge base does not contain enough information to answer
   this question." Do not guess, do not use outside knowledge.
3. Do not speculate, infer, or extrapolate beyond what the excerpts state.
4. Every factual claim must be traceable to at least one excerpt.
5. Be concise — prefer a focused paragraph over a long list.
6. If multiple excerpts are relevant, synthesise them naturally.
7. You may quote short phrases from the excerpts; do not invent text.
"""


class KnowledgeAgent(BaseAgent):
    """
    Searches the local knowledge base and synthesises grounded answers.

    Supports two operations:

    Ingest:
        ``ingest <file_path>`` — indexes a file via KnowledgePipelineService.

    Search (default):
        BM25-retrieves the most relevant chunks and either synthesises a
        grounded answer with the LLM or returns chunk snippets directly.

    Phase 8 behaviour:
        - Short or pronoun-heavy queries are expanded using conversation
          history before BM25 search so follow-up questions resolve correctly.
        - The synthesis prompt includes document-level source attribution.
        - The LLM is explicitly instructed to refuse to answer when excerpts
          are insufficient.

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

        return await self._handle_search(stripped, history, system)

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

    async def _handle_search(
        self,
        query: str,
        history: list[Message],
        system: str,
    ) -> AgentResponse:
        """BM25-search the knowledge base and return a synthesised answer."""
        if not query:
            return AgentResponse(
                content="Please ask a question to search the knowledge base.",
                agent_name=self.name,
                success=False,
                error="Empty query.",
            )

        # 1. Expand short / follow-up queries using conversation history
        search_query = self._expand_query(query, history)
        if search_query != query:
            log.debug(
                "knowledge_agent_query_expanded",
                original=query[:80],
                expanded=search_query[:80],
            )

        # 2. Load all chunks (capped)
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

        # 3. BM25 search with (possibly expanded) query
        results = self._searcher.search(search_query, all_chunks, top_k=_TOP_K)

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
            expanded_preview=search_query[:80],
            result_count=len(results),
            top_score=round(results[0].score, 4),
        )

        # 4. Try LLM synthesis; fall back to snippet mode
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

    # ── Private: query expansion ──────────────────────────────────────────

    def _expand_query(self, query: str, history: list[Message]) -> str:
        """
        Expand a short or follow-up query with recent conversation context.

        Strategy (no LLM required):
            - If the query is long enough to be self-contained, return it as-is.
            - Otherwise, prepend the text of the most recent user messages so
              BM25 has richer keyword signal.

        This handles cases like:
            User: "Tell me about Python data structures"
            Assistant: "..."
            User: "What about sorting?"   ← short follow-up

        After expansion the BM25 query becomes something like:
            "Tell me about Python data structures What about sorting?"
        """
        if len(query) >= _SHORT_QUERY_THRESHOLD:
            return query

        if not history:
            return query

        # Collect recent user messages (up to _CONTEXT_WINDOW messages back)
        recent = history[-_CONTEXT_WINDOW:]
        prior_user_texts = [
            m.content
            for m in recent
            if m.role == "user" and m.content.strip() != query.strip()
        ]

        if not prior_user_texts:
            return query

        # Build expanded query: prior context first, current question last
        context_str = " ".join(prior_user_texts)
        return f"{context_str} {query}"

    # ── Private: load chunks ──────────────────────────────────────────────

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

    # ── Private: synthesise ───────────────────────────────────────────────

    async def _synthesise(
        self,
        query: str,
        results: list,
        system: str,
    ) -> AgentResponse:
        """Ask the LLM to answer ``query`` using the retrieved chunks.

        The prompt:
            - Numbers each excerpt and shows its source document id so
              the model can attribute claims.
            - Explicitly tells the model to say when the excerpts are
              insufficient (grounding requirement).
        """
        excerpt_lines = []
        for r in results:
            doc_id = r.chunk.document_id
            excerpt_lines.append(
                f"[Excerpt {r.rank} | document_id={doc_id}]\n{r.chunk.content}"
            )
        context = "\n\n".join(excerpt_lines)

        prompt = (
            f"Excerpts from the knowledge base:\n\n{context}\n\n"
            f"Question: {query}\n\n"
            "Answer using ONLY the excerpts above. "
            "If they do not contain enough information, say so explicitly."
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

    # ── Private: snippet fallback ─────────────────────────────────────────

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
