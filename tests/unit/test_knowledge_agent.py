"""
tests/unit/test_knowledge_agent.py

Comprehensive unit tests for KnowledgeAgent (agents/knowledge_agent.py).

All tests are pure Python — no LLM, no network, no filesystem, no database.
Every dependency is replaced with a hand-written fake.

Test structure:
    TestConstruction             — accepts correct types, stores injected ports
    TestIdentity                 — name, description, system_prompt
    TestIngestCommand            — "ingest <path>" dispatching
    TestIngestErrors             — empty path, FileNotFoundError, ValueError
    TestSearchEmptyStore         — no documents → friendly message
    TestSearchNoResults          — chunks exist but no BM25 match
    TestSearchWithResults        — results returned as snippet response (no LLM)
    TestSearchLLMSynthesis       — LLM called with retrieved context
    TestSearchLLMFallback        — LLM error → snippet fallback
    TestSearchInfraErrors        — ConnectionError / TimeoutError propagate
    TestHealthCheck              — delegates to LLM provider
"""

from __future__ import annotations

import pytest

from paios.agents.knowledge_agent import KnowledgeAgent, _TOP_K, _SNIPPET_LEN
from paios.core.domain.agent import AgentResponse
from paios.core.domain.knowledge import KnowledgeChunk, KnowledgeDocument
from paios.core.ports.knowledge_searcher import KnowledgeSearcherPort, KnowledgeSearchResult
from paios.core.ports.knowledge_store import KnowledgeStorePort
from paios.core.ports.llm_provider import LLMProvider, LLMResponse, Message
from paios.core.services.knowledge_pipeline import KnowledgePipelineService


# ── Helpers ───────────────────────────────────────────────────────────────────

def _doc(id: int = 1, title: str = "Test Doc", chunk_count: int = 3) -> KnowledgeDocument:
    return KnowledgeDocument(file_path=f"/notes/{title}.md", title=title, chunk_count=chunk_count, id=id)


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


# ── Fakes ─────────────────────────────────────────────────────────────────────

class FakeLLM(LLMProvider):
    def __init__(self, response: LLMResponse | None = None, raises: Exception | None = None):
        self._response = response or _llm_response()
        self._raises = raises
        self.calls: list[dict] = []

    async def complete(self, messages, system="", temperature=None, max_tokens=None) -> LLMResponse:
        self.calls.append({"messages": messages, "system": system})
        if self._raises:
            raise self._raises
        return self._response

    async def health_check(self) -> bool:
        return True

    @property
    def model_name(self) -> str:
        return "test-model"


class FakePipeline:
    def __init__(self, doc: KnowledgeDocument | None = None, raises: Exception | None = None):
        self._doc = doc or _doc()
        self._raises = raises
        self.calls: list[str] = []

    async def ingest_file(self, file_path: str) -> KnowledgeDocument:
        self.calls.append(file_path)
        if self._raises:
            raise self._raises
        doc = KnowledgeDocument(
            file_path=file_path,
            title=self._doc.title,
            chunk_count=self._doc.chunk_count,
            id=self._doc.id,
        )
        return doc


class FakeStore(KnowledgeStorePort):
    def __init__(
        self,
        documents: list[KnowledgeDocument] | None = None,
        chunks: list[KnowledgeChunk] | None = None,
    ):
        self._documents = documents or []
        self._chunks = chunks or []

    async def list_documents(self) -> list[KnowledgeDocument]:
        return list(self._documents)

    async def get_chunks_for_document(
        self, document_id: int, limit: int = 500
    ) -> list[KnowledgeChunk]:
        return [c for c in self._chunks if c.document_id == document_id][:limit]

    # Unused in KnowledgeAgent — minimal stubs
    async def save_document(self, doc): ...
    async def get_document_by_id(self, document_id): return None
    async def get_document_by_path(self, file_path): return None
    async def delete_document(self, document_id): return False
    async def save_chunk(self, chunk): ...
    async def health_check(self) -> bool: return True


class FakeSearcher(KnowledgeSearcherPort):
    def __init__(self, results: list[KnowledgeSearchResult] | None = None):
        self._results = results or []
        self.calls: list[dict] = []

    def search(
        self, query: str, chunks: list[KnowledgeChunk], top_k: int = 5
    ) -> list[KnowledgeSearchResult]:
        self.calls.append({"query": query, "chunk_count": len(chunks), "top_k": top_k})
        return self._results[: top_k] if top_k > 0 else self._results


# ── Factory ───────────────────────────────────────────────────────────────────

def _agent(
    llm: FakeLLM | None = None,
    pipeline: FakePipeline | None = None,
    store: FakeStore | None = None,
    searcher: FakeSearcher | None = None,
) -> tuple[KnowledgeAgent, FakeLLM, FakePipeline, FakeStore, FakeSearcher]:
    llm = llm or FakeLLM()
    pipeline = pipeline or FakePipeline()
    store = store or FakeStore()
    searcher = searcher or FakeSearcher()
    agent = KnowledgeAgent(
        provider=llm,
        pipeline=pipeline,
        store=store,
        searcher=searcher,
    )
    return agent, llm, pipeline, store, searcher


# ── 1. Construction ───────────────────────────────────────────────────────────

class TestConstruction:
    def test_accepts_correct_types(self):
        agent, *_ = _agent()
        assert isinstance(agent, KnowledgeAgent)

    def test_stores_injected_ports(self):
        llm = FakeLLM()
        pipeline = FakePipeline()
        store = FakeStore()
        searcher = FakeSearcher()
        agent = KnowledgeAgent(
            provider=llm, pipeline=pipeline, store=store, searcher=searcher
        )
        assert agent._provider is llm
        assert agent._pipeline is pipeline
        assert agent._store is store
        assert agent._searcher is searcher

    def test_memory_defaults_to_none(self):
        agent, *_ = _agent()
        assert agent._memory is None


# ── 2. Identity ───────────────────────────────────────────────────────────────

class TestIdentity:
    def test_name(self):
        agent, *_ = _agent()
        assert agent.name == "knowledge_agent"

    def test_description_is_string(self):
        agent, *_ = _agent()
        assert isinstance(agent.description, str)
        assert len(agent.description) > 0

    def test_system_prompt_is_string(self):
        agent, *_ = _agent()
        assert isinstance(agent.system_prompt, str)
        assert len(agent.system_prompt) > 0


# ── 3. Ingest command ─────────────────────────────────────────────────────────

class TestIngestCommand:
    @pytest.mark.asyncio
    async def test_ingest_returns_agent_response(self):
        agent, *_ = _agent(pipeline=FakePipeline(_doc(chunk_count=3)))
        result = await agent.run("ingest /notes/test.md", [])
        assert isinstance(result, AgentResponse)

    @pytest.mark.asyncio
    async def test_ingest_calls_pipeline_with_path(self):
        pipeline = FakePipeline()
        agent, _, p, *_ = _agent(pipeline=pipeline)
        await agent.run("ingest /notes/test.md", [])
        assert "/notes/test.md" in p.calls

    @pytest.mark.asyncio
    async def test_ingest_success_true(self):
        agent, *_ = _agent()
        result = await agent.run("ingest /notes/test.md", [])
        assert result.success is True

    @pytest.mark.asyncio
    async def test_ingest_content_mentions_chunk_count(self):
        doc = _doc()
        doc.chunk_count = 7
        agent, *_ = _agent(pipeline=FakePipeline(doc))
        result = await agent.run("ingest /notes/test.md", [])
        assert "7" in result.content

    @pytest.mark.asyncio
    async def test_ingest_case_insensitive(self):
        pipeline = FakePipeline()
        agent, _, p, *_ = _agent(pipeline=pipeline)
        await agent.run("INGEST /notes/file.md", [])
        assert "/notes/file.md" in p.calls

    @pytest.mark.asyncio
    async def test_ingest_strips_extra_whitespace_from_path(self):
        pipeline = FakePipeline()
        agent, _, p, *_ = _agent(pipeline=pipeline)
        await agent.run("ingest   /notes/spaces.md  ", [])
        assert "/notes/spaces.md" in p.calls

    @pytest.mark.asyncio
    async def test_ingest_does_not_call_llm(self):
        llm = FakeLLM()
        agent, *_ = _agent(llm=llm)
        await agent.run("ingest /notes/test.md", [])
        assert llm.calls == []

    @pytest.mark.asyncio
    async def test_ingest_does_not_call_searcher(self):
        searcher = FakeSearcher()
        agent, *_ = _agent(searcher=searcher)
        await agent.run("ingest /notes/test.md", [])
        assert searcher.calls == []


# ── 4. Ingest errors ──────────────────────────────────────────────────────────

class TestIngestErrors:
    @pytest.mark.asyncio
    async def test_empty_path_returns_failure(self):
        agent, *_ = _agent()
        result = await agent.run("ingest", [])
        assert result.success is False

    @pytest.mark.asyncio
    async def test_file_not_found_propagates_as_failed_response(self):
        pipeline = FakePipeline(raises=FileNotFoundError("no such file"))
        agent, *_ = _agent(pipeline=pipeline)
        result = await agent.run("ingest /missing.md", [])
        assert result.success is False

    @pytest.mark.asyncio
    async def test_value_error_propagates_as_failed_response(self):
        pipeline = FakePipeline(raises=ValueError("unsupported type"))
        agent, *_ = _agent(pipeline=pipeline)
        result = await agent.run("ingest /notes/file.pdf", [])
        assert result.success is False


# ── 5. Search — empty store ───────────────────────────────────────────────────

class TestSearchEmptyStore:
    @pytest.mark.asyncio
    async def test_returns_agent_response(self):
        agent, *_ = _agent(store=FakeStore())
        result = await agent.run("What is PAIOS?", [])
        assert isinstance(result, AgentResponse)

    @pytest.mark.asyncio
    async def test_success_true_for_empty_store(self):
        agent, *_ = _agent(store=FakeStore())
        result = await agent.run("What is PAIOS?", [])
        assert result.success is True

    @pytest.mark.asyncio
    async def test_content_mentions_ingest_hint(self):
        agent, *_ = _agent(store=FakeStore())
        result = await agent.run("What is PAIOS?", [])
        assert "ingest" in result.content.lower()

    @pytest.mark.asyncio
    async def test_llm_not_called_for_empty_store(self):
        llm = FakeLLM()
        agent, *_ = _agent(llm=llm, store=FakeStore())
        await agent.run("What is PAIOS?", [])
        assert llm.calls == []

    @pytest.mark.asyncio
    async def test_searcher_not_called_for_empty_store(self):
        searcher = FakeSearcher()
        agent, *_ = _agent(store=FakeStore(), searcher=searcher)
        await agent.run("What is PAIOS?", [])
        assert searcher.calls == []


# ── 6. Search — no BM25 results ───────────────────────────────────────────────

class TestSearchNoResults:
    @pytest.mark.asyncio
    async def test_returns_no_results_message(self):
        doc = _doc()
        chunk = _chunk(doc_id=1, content="Completely unrelated content.")
        store = FakeStore(documents=[doc], chunks=[chunk])
        searcher = FakeSearcher(results=[])  # empty
        agent, *_ = _agent(store=store, searcher=searcher)
        result = await agent.run("quantum physics", [])
        assert result.success is True
        assert "no results" in result.content.lower() or "not found" in result.content.lower()

    @pytest.mark.asyncio
    async def test_llm_not_called_when_no_results(self):
        llm = FakeLLM()
        doc = _doc()
        chunk = _chunk(doc_id=1)
        store = FakeStore(documents=[doc], chunks=[chunk])
        searcher = FakeSearcher(results=[])
        agent, *_ = _agent(llm=llm, store=store, searcher=searcher)
        await agent.run("quantum physics", [])
        assert llm.calls == []

    @pytest.mark.asyncio
    async def test_searcher_called_with_all_chunks(self):
        doc = _doc()
        chunks = [_chunk(doc_id=1, idx=i, content=f"Chunk {i}") for i in range(3)]
        store = FakeStore(documents=[doc], chunks=chunks)
        searcher = FakeSearcher(results=[])
        agent, *_ = _agent(store=store, searcher=searcher)
        await agent.run("some query", [])
        assert searcher.calls[0]["chunk_count"] == 3

    @pytest.mark.asyncio
    async def test_searcher_called_with_top_k(self):
        doc = _doc()
        chunk = _chunk(doc_id=1)
        store = FakeStore(documents=[doc], chunks=[chunk])
        searcher = FakeSearcher(results=[])
        agent, *_ = _agent(store=store, searcher=searcher)
        await agent.run("some query", [])
        assert searcher.calls[0]["top_k"] == _TOP_K


# ── 7. Search — results returned as snippets (no LLM) ────────────────────────

class TestSearchWithResults:
    def _setup(self, content: str = "PAIOS is a personal AI OS."):
        doc = _doc()
        chunk = _chunk(doc_id=1, content=content)
        store = FakeStore(documents=[doc], chunks=[chunk])
        result = _result(chunk, score=0.9, rank=1)
        searcher = FakeSearcher(results=[result])
        # LLM raises so we exercise snippet path
        llm = FakeLLM(raises=RuntimeError("LLM unavailable"))
        agent, *_ = _agent(llm=llm, store=store, searcher=searcher)
        return agent, chunk

    @pytest.mark.asyncio
    async def test_returns_success(self):
        agent, _ = self._setup()
        result = await agent.run("What is PAIOS?", [])
        assert result.success is True

    @pytest.mark.asyncio
    async def test_content_contains_chunk_text(self):
        agent, chunk = self._setup()
        result = await agent.run("What is PAIOS?", [])
        assert chunk.content[:20] in result.content

    @pytest.mark.asyncio
    async def test_snippet_truncated_to_limit(self):
        long_content = "X" * (_SNIPPET_LEN + 100)
        agent, _ = self._setup(content=long_content)
        result = await agent.run("query", [])
        # snippet itself is capped; ellipsis appended
        assert "…" in result.content

    @pytest.mark.asyncio
    async def test_used_llm_false_in_snippet_mode(self):
        agent, _ = self._setup()
        result = await agent.run("What is PAIOS?", [])
        assert result.used_llm is False


# ── 8. Search — LLM synthesis ─────────────────────────────────────────────────

class TestSearchLLMSynthesis:
    def _setup(self, llm_content: str = "PAIOS stands for Personal AI Operating System."):
        doc = _doc()
        chunk = _chunk(doc_id=1, content="PAIOS is a personal AI OS.")
        store = FakeStore(documents=[doc], chunks=[chunk])
        result = _result(chunk, score=0.9, rank=1)
        searcher = FakeSearcher(results=[result])
        llm = FakeLLM(response=_llm_response(content=llm_content))
        agent, *_ = _agent(llm=llm, store=store, searcher=searcher)
        return agent, llm

    @pytest.mark.asyncio
    async def test_llm_called_when_results_exist(self):
        agent, llm = self._setup()
        await agent.run("What is PAIOS?", [])
        assert len(llm.calls) == 1

    @pytest.mark.asyncio
    async def test_response_content_is_llm_output(self):
        answer = "PAIOS stands for Personal AI Operating System."
        agent, _ = self._setup(llm_content=answer)
        result = await agent.run("What is PAIOS?", [])
        assert result.content == answer

    @pytest.mark.asyncio
    async def test_used_llm_true_in_synthesis_mode(self):
        agent, _ = self._setup()
        result = await agent.run("What is PAIOS?", [])
        assert result.used_llm is True

    @pytest.mark.asyncio
    async def test_llm_prompt_contains_chunk_content(self):
        agent, llm = self._setup()
        await agent.run("What is PAIOS?", [])
        prompt_text = llm.calls[0]["messages"][0].content
        assert "PAIOS is a personal AI OS." in prompt_text

    @pytest.mark.asyncio
    async def test_llm_prompt_contains_query(self):
        agent, llm = self._setup()
        await agent.run("What is PAIOS?", [])
        prompt_text = llm.calls[0]["messages"][0].content
        assert "What is PAIOS?" in prompt_text

    @pytest.mark.asyncio
    async def test_success_true(self):
        agent, _ = self._setup()
        result = await agent.run("What is PAIOS?", [])
        assert result.success is True

    @pytest.mark.asyncio
    async def test_model_populated(self):
        agent, _ = self._setup()
        result = await agent.run("What is PAIOS?", [])
        assert result.model == "test-model"


# ── 9. LLM fallback to snippets on error ──────────────────────────────────────

class TestSearchLLMFallback:
    @pytest.mark.asyncio
    async def test_runtime_error_falls_back_to_snippets(self):
        doc = _doc()
        chunk = _chunk(doc_id=1, content="Fallback content here.")
        store = FakeStore(documents=[doc], chunks=[chunk])
        result = _result(chunk, score=1.0, rank=1)
        searcher = FakeSearcher(results=[result])
        llm = FakeLLM(raises=RuntimeError("LLM exploded"))
        agent, *_ = _agent(llm=llm, store=store, searcher=searcher)
        response = await agent.run("some query", [])
        assert response.success is True
        assert "Fallback content here." in response.content

    @pytest.mark.asyncio
    async def test_connection_error_propagates(self):
        doc = _doc()
        chunk = _chunk(doc_id=1, content="Some content.")
        store = FakeStore(documents=[doc], chunks=[chunk])
        result = _result(chunk)
        searcher = FakeSearcher(results=[result])
        llm = FakeLLM(raises=ConnectionError("no route to host"))
        agent, *_ = _agent(llm=llm, store=store, searcher=searcher)
        with pytest.raises(ConnectionError):
            await agent.run("query", [])

    @pytest.mark.asyncio
    async def test_timeout_error_propagates(self):
        doc = _doc()
        chunk = _chunk(doc_id=1, content="Some content.")
        store = FakeStore(documents=[doc], chunks=[chunk])
        result = _result(chunk)
        searcher = FakeSearcher(results=[result])
        llm = FakeLLM(raises=TimeoutError("timed out"))
        agent, *_ = _agent(llm=llm, store=store, searcher=searcher)
        with pytest.raises(TimeoutError):
            await agent.run("query", [])


# ── 10. Health check ──────────────────────────────────────────────────────────

class TestHealthCheck:
    @pytest.mark.asyncio
    async def test_health_check_true_when_llm_healthy(self):
        agent, *_ = _agent(llm=FakeLLM())
        assert await agent.health_check() is True

    @pytest.mark.asyncio
    async def test_health_check_false_when_llm_raises(self):
        class BrokenLLM(FakeLLM):
            async def health_check(self) -> bool:
                raise ConnectionError("down")

        agent, *_ = _agent(llm=BrokenLLM())
        assert await agent.health_check() is False


# ── 11. Empty query ───────────────────────────────────────────────────────────

class TestEmptyQuery:
    @pytest.mark.asyncio
    async def test_empty_query_returns_failure(self):
        doc = _doc()
        chunk = _chunk(doc_id=1)
        store = FakeStore(documents=[doc], chunks=[chunk])
        agent, *_ = _agent(store=store)
        result = await agent.run("", [])
        assert result.success is False

    @pytest.mark.asyncio
    async def test_whitespace_query_returns_failure(self):
        doc = _doc()
        chunk = _chunk(doc_id=1)
        store = FakeStore(documents=[doc], chunks=[chunk])
        agent, *_ = _agent(store=store)
        result = await agent.run("   ", [])
        assert result.success is False


# ── 12. Multi-document store ──────────────────────────────────────────────────

class TestMultiDocumentStore:
    @pytest.mark.asyncio
    async def test_chunks_from_multiple_docs_are_searched(self):
        docs = [_doc(id=1, title="Doc A"), _doc(id=2, title="Doc B")]
        chunks = [
            _chunk(doc_id=1, idx=0, content="Alpha content."),
            _chunk(doc_id=2, idx=0, content="Beta content."),
        ]
        searcher = FakeSearcher(results=[])
        store = FakeStore(documents=docs, chunks=chunks)
        agent, *_ = _agent(store=store, searcher=searcher)
        await agent.run("query", [])
        assert searcher.calls[0]["chunk_count"] == 2
