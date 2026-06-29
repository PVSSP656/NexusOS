"""
tests/unit/test_knowledge_quality.py — Phase 8: Knowledge Quality unit tests.

Tests the new Phase 8 behaviour added to KnowledgeAgent:
    1. Conversation-aware query expansion (_expand_query)
    2. Top-K retrieval (unchanged constant, but tested explicitly)
    3. Grounding: synthesis prompt includes "say so" instruction
    4. Source attribution: excerpts include document_id
    5. Full search path with expanded query is exercised end-to-end

All tests are pure Python — no LLM, no network, no filesystem, no database.
"""

from __future__ import annotations

import pytest

from paios.agents.knowledge_agent import (
    KnowledgeAgent,
    _TOP_K,
    _SNIPPET_LEN,
    _SHORT_QUERY_THRESHOLD,
    _CONTEXT_WINDOW,
)
from paios.core.domain.agent import AgentResponse
from paios.core.domain.knowledge import KnowledgeChunk, KnowledgeDocument
from paios.core.ports.knowledge_searcher import KnowledgeSearcherPort, KnowledgeSearchResult
from paios.core.ports.knowledge_store import KnowledgeStorePort
from paios.core.ports.llm_provider import LLMProvider, LLMResponse, Message
from paios.core.services.knowledge_pipeline import KnowledgePipelineService


# ── Helpers ───────────────────────────────────────────────────────────────────

def _doc(id: int = 1, title: str = "Test Doc", chunk_count: int = 3) -> KnowledgeDocument:
    return KnowledgeDocument(
        file_path=f"/notes/{title}.md",
        title=title,
        chunk_count=chunk_count,
        id=id,
    )


def _chunk(doc_id: int = 1, idx: int = 0, content: str = "Some content here.") -> KnowledgeChunk:
    return KnowledgeChunk(document_id=doc_id, chunk_index=idx, content=content, id=idx + 1)


def _result(chunk: KnowledgeChunk, score: float = 1.0, rank: int = 1) -> KnowledgeSearchResult:
    return KnowledgeSearchResult(chunk=chunk, score=score, rank=rank)


def _llm_response(content: str = "LLM answer.") -> LLMResponse:
    return LLMResponse(
        content=content,
        model="test-model",
        prompt_tokens=10,
        completion_tokens=5,
        latency_ms=50.0,
    )


def _msg(role: str, content: str) -> Message:
    return Message(role=role, content=content)


# ── Fakes ─────────────────────────────────────────────────────────────────────

class FakeLLM(LLMProvider):
    def __init__(self, response: LLMResponse | None = None, raises: Exception | None = None):
        self._response = response or _llm_response()
        self._raises = raises
        self.calls: list[dict] = []

    @property
    def model_name(self) -> str:
        return "fake-model"

    async def complete(self, messages, system="", temperature=0.7, max_tokens=None):
        self.calls.append({"messages": messages, "system": system})
        if self._raises:
            raise self._raises
        return self._response

    async def health_check(self) -> bool:
        return True


class FakeStore(KnowledgeStorePort):
    def __init__(self, docs=None, chunks_per_doc=None):
        self._docs = docs or []
        self._chunks = chunks_per_doc or {}

    async def list_documents(self):
        return self._docs

    async def get_chunks_for_document(self, doc_id, limit=None):
        chunks = self._chunks.get(doc_id, [])
        return chunks[:limit] if limit else chunks

    async def save_document(self, doc): return doc
    async def save_chunk(self, chunk): return chunk
    async def save_chunks(self, chunks): return chunks
    async def get_document_by_path(self, path): return None
    async def get_document_by_id(self, doc_id): return None
    async def update_chunk_count(self, doc_id, count): pass
    async def delete_document(self, doc_id): pass
    async def health_check(self): return True


class FakeSearcher(KnowledgeSearcherPort):
    def __init__(self, results=None, capture_query=False):
        self._results = results or []
        self.captured_query: str | None = None
        self._capture = capture_query

    def search(self, query, chunks, top_k=5):
        if self._capture:
            self.captured_query = query
        return self._results


class FakePipeline:
    def __init__(self, doc=None):
        self._doc = doc or _doc()

    async def ingest_file(self, path):
        return self._doc


def _agent(
    llm=None,
    store=None,
    searcher=None,
    pipeline=None,
) -> KnowledgeAgent:
    return KnowledgeAgent(
        provider=llm or FakeLLM(),
        pipeline=pipeline or FakePipeline(),
        store=store or FakeStore(),
        searcher=searcher or FakeSearcher(),
    )


# ── Tests: query expansion logic ──────────────────────────────────────────────

class TestQueryExpansion:
    """Unit tests for _expand_query — isolated, no async needed."""

    def _agent(self):
        return _agent()

    def test_long_query_not_expanded(self):
        """A query >= _SHORT_QUERY_THRESHOLD chars is returned unchanged."""
        agent = self._agent()
        long_q = "x" * _SHORT_QUERY_THRESHOLD
        result = agent._expand_query(long_q, history=[])
        assert result == long_q

    def test_short_query_no_history_unchanged(self):
        """Short query with empty history is not expanded."""
        agent = self._agent()
        result = agent._expand_query("What?", history=[])
        assert result == "What?"

    def test_short_query_expanded_with_prior_user_message(self):
        """Short follow-up is expanded by prepending the previous user turn."""
        agent = self._agent()
        history = [
            _msg("user", "Tell me about Python sorting algorithms"),
            _msg("assistant", "Python has several sorting algorithms..."),
        ]
        result = agent._expand_query("What math?", history)
        assert "Python sorting algorithms" in result
        assert "What math?" in result

    def test_current_query_not_duplicated(self):
        """The current query text is not repeated from history."""
        agent = self._agent()
        query = "What math?"
        history = [
            _msg("user", query),  # same text in history
            _msg("assistant", "Some answer"),
        ]
        result = agent._expand_query(query, history)
        # Should not appear twice — current query added once at the end
        assert result.count(query) == 1

    def test_only_user_messages_used(self):
        """Assistant messages are not included in the expansion."""
        agent = self._agent()
        history = [
            _msg("user", "sorting algorithms"),
            _msg("assistant", "SHOULD NOT APPEAR in expanded query text"),
        ]
        result = agent._expand_query("speed?", history)
        assert "SHOULD NOT APPEAR" not in result

    def test_history_capped_at_context_window(self):
        """Only the last _CONTEXT_WINDOW messages are considered."""
        agent = self._agent()
        history = (
            [_msg("user", f"old message {i}") for i in range(20)]
            + [_msg("user", "recent topic")]
            + [_msg("assistant", "reply")]
        )
        result = agent._expand_query("more?", history)
        # "recent topic" should be in the expanded query
        assert "recent topic" in result
        # Very old messages beyond _CONTEXT_WINDOW should not be
        assert "old message 0" not in result

    def test_query_at_threshold_boundary_not_expanded(self):
        """Query of exactly _SHORT_QUERY_THRESHOLD chars is not expanded."""
        agent = self._agent()
        boundary_q = "x" * _SHORT_QUERY_THRESHOLD
        history = [_msg("user", "prior context")]
        result = agent._expand_query(boundary_q, history)
        assert result == boundary_q
        assert "prior context" not in result

    def test_query_one_below_threshold_is_expanded(self):
        """Query of _SHORT_QUERY_THRESHOLD - 1 chars is expanded."""
        agent = self._agent()
        short_q = "x" * (_SHORT_QUERY_THRESHOLD - 1)
        history = [_msg("user", "prior context")]
        result = agent._expand_query(short_q, history)
        assert "prior context" in result


# ── Tests: synthesis prompt grounding ─────────────────────────────────────────

class TestSynthesisGrounding:
    """Verify the prompt passed to the LLM enforces grounding."""

    @pytest.mark.asyncio
    async def test_synthesis_prompt_contains_grounding_instruction(self):
        """The prompt sent to the LLM must instruct it to say so when insufficient."""
        llm = FakeLLM()
        chunk = _chunk(doc_id=1, content="Mitosis is cell division.")
        store = FakeStore(
            docs=[_doc(id=1)],
            chunks_per_doc={1: [chunk]},
        )
        searcher = FakeSearcher(results=[_result(chunk)])
        agent = _agent(llm=llm, store=store, searcher=searcher)

        await agent.run(user_text="What is mitosis?", history=[], system="")

        assert llm.calls, "LLM should have been called"
        prompt_content = llm.calls[0]["messages"][0].content
        # Must instruct the model to admit when it doesn't know
        assert "insufficient" in prompt_content.lower() or "say so" in prompt_content.lower()

    @pytest.mark.asyncio
    async def test_synthesis_prompt_contains_source_attribution(self):
        """Each excerpt in the prompt must include document_id for traceability."""
        llm = FakeLLM()
        chunk = _chunk(doc_id=42, content="Newton discovered gravity.")
        store = FakeStore(
            docs=[_doc(id=42)],
            chunks_per_doc={42: [chunk]},
        )
        searcher = FakeSearcher(results=[_result(chunk)])
        agent = _agent(llm=llm, store=store, searcher=searcher)

        await agent.run(user_text="Who discovered gravity?", history=[], system="")

        prompt_content = llm.calls[0]["messages"][0].content
        assert "document_id=42" in prompt_content

    @pytest.mark.asyncio
    async def test_synthesis_prompt_contains_all_top_k_excerpts(self):
        """All retrieved results appear in the synthesis prompt."""
        llm = FakeLLM()
        chunks = [
            _chunk(doc_id=1, idx=i, content=f"Content chunk {i}.") for i in range(3)
        ]
        results = [_result(c, rank=i + 1) for i, c in enumerate(chunks)]
        store = FakeStore(docs=[_doc(id=1)], chunks_per_doc={1: chunks})
        searcher = FakeSearcher(results=results)
        agent = _agent(llm=llm, store=store, searcher=searcher)

        await agent.run(user_text="Tell me everything", history=[], system="")

        prompt_content = llm.calls[0]["messages"][0].content
        for c in chunks:
            assert c.content in prompt_content

    @pytest.mark.asyncio
    async def test_system_prompt_contains_grounding_rules(self):
        """The system prompt passed to the LLM must include grounding rules."""
        from paios.agents.knowledge_agent import _SYSTEM_PROMPT

        assert "ONLY" in _SYSTEM_PROMPT
        assert "does not contain" in _SYSTEM_PROMPT.lower() or "not contain" in _SYSTEM_PROMPT.lower()


# ── Tests: Top-K retrieval ─────────────────────────────────────────────────────

class TestTopKRetrieval:

    @pytest.mark.asyncio
    async def test_searcher_called_with_top_k(self):
        """BM25 searcher is invoked with the configured _TOP_K."""
        class CapturingSearcher(KnowledgeSearcherPort):
            def __init__(self, result):
                self.top_k_used: int | None = None
                self._result = result

            def search(self, query, chunks, top_k=5):
                self.top_k_used = top_k
                return [self._result]

        chunk = _chunk(content="Some useful content about Python.")
        searcher = CapturingSearcher(_result(chunk))
        store = FakeStore(docs=[_doc()], chunks_per_doc={1: [chunk]})
        agent = _agent(store=store, searcher=searcher)

        await agent.run(user_text="Python content", history=[], system="")

        assert searcher.top_k_used == _TOP_K

    def test_top_k_constant_is_positive(self):
        assert _TOP_K > 0

    def test_top_k_constant_value(self):
        """_TOP_K should be 5 (Phase 8 spec)."""
        assert _TOP_K == 5


# ── Tests: conversation-aware search (end-to-end) ─────────────────────────────

class TestConversationAwareRetrieval:

    @pytest.mark.asyncio
    async def test_short_followup_uses_expanded_query(self):
        """A short follow-up question sends an expanded query to BM25."""
        searcher = FakeSearcher(results=[], capture_query=True)
        store = FakeStore(docs=[_doc()], chunks_per_doc={1: [_chunk()]})
        agent = _agent(store=store, searcher=searcher)

        history = [
            _msg("user", "Tell me about Python data structures"),
            _msg("assistant", "Python has lists, dicts, sets, and tuples."),
        ]
        await agent.run(user_text="What math?", history=history, system="")

        assert searcher.captured_query is not None
        # The expanded query should contain the prior user text
        assert "Python data structures" in searcher.captured_query
        assert "What math?" in searcher.captured_query

    @pytest.mark.asyncio
    async def test_long_query_not_expanded(self):
        """A long self-contained query goes to BM25 unchanged."""
        searcher = FakeSearcher(results=[], capture_query=True)
        store = FakeStore(docs=[_doc()], chunks_per_doc={1: [_chunk()]})
        agent = _agent(store=store, searcher=searcher)

        long_q = "Explain the differences between quicksort and mergesort in detail"
        history = [
            _msg("user", "completely unrelated previous topic"),
            _msg("assistant", "Some reply"),
        ]
        await agent.run(user_text=long_q, history=history, system="")

        assert searcher.captured_query == long_q

    @pytest.mark.asyncio
    async def test_empty_history_short_query_unchanged(self):
        """Short query with no history is not expanded."""
        searcher = FakeSearcher(results=[], capture_query=True)
        store = FakeStore(docs=[_doc()], chunks_per_doc={1: [_chunk()]})
        agent = _agent(store=store, searcher=searcher)

        await agent.run(user_text="Why?", history=[], system="")

        assert searcher.captured_query == "Why?"


# ── Tests: grounding in no-results scenario ────────────────────────────────────

class TestGroundedNoResults:

    @pytest.mark.asyncio
    async def test_no_results_returns_not_found_message(self):
        """When BM25 finds nothing, the response says so — LLM is not called."""
        llm = FakeLLM()
        searcher = FakeSearcher(results=[])  # BM25 returns nothing
        store = FakeStore(docs=[_doc()], chunks_per_doc={1: [_chunk()]})
        agent = _agent(llm=llm, store=store, searcher=searcher)

        response = await agent.run(
            user_text="quantum teleportation",
            history=[],
            system="",
        )

        assert response.success
        assert "No results" in response.content
        assert not llm.calls  # LLM must NOT be called when there's no context

    @pytest.mark.asyncio
    async def test_empty_store_does_not_call_llm(self):
        """Empty knowledge base → early return without LLM call."""
        llm = FakeLLM()
        store = FakeStore(docs=[], chunks_per_doc={})
        agent = _agent(llm=llm, store=store)

        response = await agent.run(
            user_text="anything", history=[], system=""
        )

        assert response.success
        assert "empty" in response.content.lower()
        assert not llm.calls


# ── Tests: snippet fallback still works ───────────────────────────────────────

class TestSnippetFallback:

    @pytest.mark.asyncio
    async def test_llm_error_falls_back_to_snippets(self):
        """LLM errors cause snippet fallback, not a crash."""
        llm = FakeLLM(raises=RuntimeError("LLM unavailable"))
        chunk = _chunk(content="Fallback content here.")
        store = FakeStore(docs=[_doc()], chunks_per_doc={1: [chunk]})
        searcher = FakeSearcher(results=[_result(chunk)])
        agent = _agent(llm=llm, store=store, searcher=searcher)

        response = await agent.run(
            user_text="some question", history=[], system=""
        )

        assert response.success
        assert "Fallback content here." in response.content

    @pytest.mark.asyncio
    async def test_snippet_content_truncated_to_snippet_len(self):
        """Snippets are capped at _SNIPPET_LEN characters."""
        long_content = "A" * (_SNIPPET_LEN + 100)
        chunk = _chunk(content=long_content)
        llm = FakeLLM(raises=RuntimeError("no llm"))
        store = FakeStore(docs=[_doc()], chunks_per_doc={1: [chunk]})
        searcher = FakeSearcher(results=[_result(chunk)])
        agent = _agent(llm=llm, store=store, searcher=searcher)

        response = await agent.run(user_text="anything", history=[], system="")

        assert "…" in response.content
        # Extract just the snippet text: after "[1] (score=X.XXXX) "
        # Format is: "[rank] (score=N.NNNN) <snippet>"
        import re
        match = re.search(r"\(score=[\d.]+\) (.+)", response.content, re.DOTALL)
        assert match, "Could not find score label in snippet response"
        snippet_text = match.group(1).strip()
        # snippet_text is content[:_SNIPPET_LEN] + "…" — length must be <= _SNIPPET_LEN + 1
        assert len(snippet_text) <= _SNIPPET_LEN + 1  # +1 for the "…" character


# ── Tests: infrastructure errors propagate ────────────────────────────────────

class TestInfrastructureErrors:

    @pytest.mark.asyncio
    async def test_connection_error_propagates(self):
        llm = FakeLLM(raises=ConnectionError("LLM unreachable"))
        chunk = _chunk(content="content")
        store = FakeStore(docs=[_doc()], chunks_per_doc={1: [chunk]})
        searcher = FakeSearcher(results=[_result(chunk)])
        agent = _agent(llm=llm, store=store, searcher=searcher)

        with pytest.raises(ConnectionError):
            await agent.run(user_text="question", history=[], system="")

    @pytest.mark.asyncio
    async def test_timeout_error_propagates(self):
        llm = FakeLLM(raises=TimeoutError("LLM timed out"))
        chunk = _chunk(content="content")
        store = FakeStore(docs=[_doc()], chunks_per_doc={1: [chunk]})
        searcher = FakeSearcher(results=[_result(chunk)])
        agent = _agent(llm=llm, store=store, searcher=searcher)

        with pytest.raises(TimeoutError):
            await agent.run(user_text="question", history=[], system="")
