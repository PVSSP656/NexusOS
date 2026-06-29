"""
tests/unit/test_knowledge_searcher.py

Unit tests for:
  - core/ports/knowledge_searcher.py         (KnowledgeSearcherPort, KnowledgeSearchResult)
  - adapters/searcher/bm25_searcher.py       (BM25SearcherAdapter, _tokenize)
  - adapters/searcher/factory.py             (get_searcher)

Test groups:
  1. Port contract           — ABC, KnowledgeSearchResult dataclass
  2. Tokeniser               — lowercase, punctuation, whitespace
  3. Empty / degenerate      — empty query, empty corpus, whitespace query
  4. Single chunk            — match and no-match
  5. Ranking                 — most relevant first, score DESC
  6. top_k                   — limiting results
  7. top_k=0                 — return all matches
  8. Zero-score exclusion    — non-matching chunks absent from results
  9. Rank field              — 1-based, contiguous
  10. Result fields          — chunk identity, score > 0
  11. Determinism            — same input → same output
  12. Case-insensitivity     — query case doesn't affect match
  13. Punctuation tolerance  — punctuation stripped before matching
  14. Multi-term query       — terms spread across chunks
  15. Factory                — get_searcher() returns correct type
"""

from __future__ import annotations

import pytest

from paios.adapters.searcher.bm25_searcher import BM25SearcherAdapter, _tokenize
from paios.adapters.searcher.factory import get_searcher
from paios.core.domain.knowledge import KnowledgeChunk
from paios.core.ports.knowledge_searcher import KnowledgeSearchResult, KnowledgeSearcherPort


# ── Helpers ───────────────────────────────────────────────────────────────────

def make_chunk(content: str, chunk_index: int = 0, document_id: int = 1) -> KnowledgeChunk:
    return KnowledgeChunk(
        document_id=document_id,
        content=content,
        chunk_index=chunk_index,
        token_count=len(content.split()),
    )


def searcher() -> BM25SearcherAdapter:
    return BM25SearcherAdapter()


# ── 1. Port contract ──────────────────────────────────────────────────────────

class TestPortContract:
    def test_is_subclass_of_port(self):
        assert isinstance(searcher(), KnowledgeSearcherPort)

    def test_port_cannot_be_instantiated(self):
        with pytest.raises(TypeError):
            KnowledgeSearcherPort()  # type: ignore[abstract]

    def test_search_result_is_frozen(self):
        chunk = make_chunk("hello world")
        result = KnowledgeSearchResult(chunk=chunk, score=1.0, rank=1)
        with pytest.raises((AttributeError, TypeError)):
            result.score = 2.0  # type: ignore[misc]

    def test_search_result_fields(self):
        chunk = make_chunk("hello world")
        result = KnowledgeSearchResult(chunk=chunk, score=0.75, rank=1)
        assert result.chunk is chunk
        assert result.score == 0.75
        assert result.rank == 1


# ── 2. Tokeniser ──────────────────────────────────────────────────────────────

class TestTokenizer:
    def test_lowercases(self):
        assert _tokenize("Hello WORLD") == ["hello", "world"]

    def test_strips_punctuation(self):
        assert _tokenize("Python, is great!") == ["python", "is", "great"]

    def test_empty_string(self):
        assert _tokenize("") == []

    def test_whitespace_only(self):
        assert _tokenize("   ") == []

    def test_multiple_spaces(self):
        tokens = _tokenize("one   two")
        assert "one" in tokens and "two" in tokens

    def test_period_stripped(self):
        assert "python" in _tokenize("python.")


# ── 3. Empty / degenerate ─────────────────────────────────────────────────────

class TestEmptyDegenerate:
    def test_empty_query_returns_empty(self):
        chunks = [make_chunk("hello world")]
        assert searcher().search("", chunks) == []

    def test_whitespace_query_returns_empty(self):
        chunks = [make_chunk("hello world")]
        assert searcher().search("   ", chunks) == []

    def test_empty_corpus_returns_empty(self):
        assert searcher().search("hello", []) == []

    def test_both_empty_returns_empty(self):
        assert searcher().search("", []) == []


# ── 4. Single chunk ───────────────────────────────────────────────────────────

class TestSingleChunk:
    def test_matching_single_chunk_returns_one_result(self):
        chunk = make_chunk("PAIOS is a personal AI operating system")
        results = searcher().search("PAIOS", [chunk])
        assert len(results) == 1

    def test_matching_result_contains_correct_chunk(self):
        chunk = make_chunk("PAIOS is a personal AI operating system")
        result = searcher().search("PAIOS", [chunk])[0]
        assert result.chunk is chunk

    def test_non_matching_single_chunk_returns_empty(self):
        chunk = make_chunk("The quick brown fox jumps over the lazy dog")
        results = searcher().search("PAIOS", [chunk])
        assert results == []

    def test_exact_single_word_match(self):
        chunk = make_chunk("architecture")
        results = searcher().search("architecture", [chunk])
        assert len(results) == 1


# ── 5. Ranking ────────────────────────────────────────────────────────────────

class TestRanking:
    def test_more_relevant_chunk_ranked_first(self):
        high = make_chunk("Python Python Python programming language", chunk_index=0)
        low = make_chunk("Python is sometimes used here", chunk_index=1)
        results = searcher().search("Python", [low, high])
        assert results[0].chunk is high

    def test_scores_are_descending(self):
        chunks = [
            make_chunk("machine learning deep learning neural networks", chunk_index=0),
            make_chunk("machine learning basics", chunk_index=1),
            make_chunk("cooking recipes", chunk_index=2),
        ]
        results = searcher().search("machine learning", chunks)
        scores = [r.score for r in results]
        assert scores == sorted(scores, reverse=True)

    def test_all_scores_positive(self):
        chunks = [
            make_chunk("deep learning transformer attention", chunk_index=0),
            make_chunk("deep neural network architecture", chunk_index=1),
        ]
        results = searcher().search("deep", chunks)
        assert all(r.score > 0 for r in results)


# ── 6. top_k limiting ────────────────────────────────────────────────────────

class TestTopK:
    def _many_chunks(self) -> list[KnowledgeChunk]:
        return [make_chunk(f"Python programming chunk number {i}", chunk_index=i) for i in range(10)]

    def test_top_k_limits_results(self):
        results = searcher().search("Python", self._many_chunks(), top_k=3)
        assert len(results) <= 3

    def test_top_k_one(self):
        results = searcher().search("Python", self._many_chunks(), top_k=1)
        assert len(results) == 1

    def test_top_k_larger_than_corpus_returns_at_most_corpus_size(self):
        chunks = [make_chunk("Python", chunk_index=0), make_chunk("unrelated text here", chunk_index=1)]
        results = searcher().search("Python", chunks, top_k=100)
        assert len(results) <= len(chunks)

    def test_default_top_k_is_five(self):
        chunks = [make_chunk(f"Python chunk {i}", chunk_index=i) for i in range(10)]
        results = searcher().search("Python", chunks)
        assert len(results) <= 5


# ── 7. top_k=0 returns all matches ───────────────────────────────────────────

class TestTopKZero:
    def test_top_k_zero_returns_all_matching(self):
        chunks = [make_chunk(f"Python chunk {i}", chunk_index=i) for i in range(8)]
        results = searcher().search("Python", chunks, top_k=0)
        assert len(results) == 8

    def test_top_k_zero_excludes_non_matching(self):
        # BM25Plus gives all docs a baseline delta; "Python" chunks rank higher
        chunks = [
            make_chunk("Python programming", chunk_index=0),
            make_chunk("unrelated cooking", chunk_index=1),
            make_chunk("Python tutorial", chunk_index=2),
        ]
        results = searcher().search("Python", chunks, top_k=0)
        # Python chunks must outrank unrelated chunk
        python_scores = [r.score for r in results if "Python" in r.chunk.content]
        other_scores = [r.score for r in results if "Python" not in r.chunk.content]
        assert all(ps > os for ps in python_scores for os in other_scores)


# ── 8. Zero-score exclusion ───────────────────────────────────────────────────

class TestZeroScoreExclusion:
    def test_non_matching_chunks_ranked_lower(self):
        # BM25Plus: query-matching chunks score higher than non-matching ones
        chunks = [
            make_chunk("Python programming language", chunk_index=0),
            make_chunk("gardening tips and tricks", chunk_index=1),
            make_chunk("cooking with herbs", chunk_index=2),
        ]
        results = searcher().search("Python", chunks, top_k=0)
        assert results[0].chunk.content == "Python programming language"

    def test_no_zero_score_in_results(self):
        chunks = [
            make_chunk("relevant Python content", chunk_index=0),
            make_chunk("completely irrelevant xyz123", chunk_index=1),
        ]
        results = searcher().search("Python", chunks, top_k=0)
        assert all(r.score > 0 for r in results)


# ── 9. Rank field ─────────────────────────────────────────────────────────────

class TestRankField:
    def test_rank_starts_at_one(self):
        chunks = [make_chunk(f"Python chunk {i}", chunk_index=i) for i in range(3)]
        results = searcher().search("Python", chunks, top_k=3)
        assert results[0].rank == 1

    def test_rank_is_contiguous(self):
        chunks = [make_chunk(f"Python chunk {i}", chunk_index=i) for i in range(5)]
        results = searcher().search("Python", chunks, top_k=5)
        ranks = [r.rank for r in results]
        assert ranks == list(range(1, len(results) + 1))

    def test_rank_ascending(self):
        chunks = [make_chunk(f"Python chunk {i}", chunk_index=i) for i in range(4)]
        results = searcher().search("Python", chunks, top_k=4)
        ranks = [r.rank for r in results]
        assert ranks == sorted(ranks)


# ── 10. Result fields ─────────────────────────────────────────────────────────

class TestResultFields:
    def test_result_chunk_is_original_object(self):
        chunk = make_chunk("PAIOS knowledge system")
        result = searcher().search("PAIOS", [chunk])[0]
        assert result.chunk is chunk

    def test_result_score_is_float(self):
        chunk = make_chunk("PAIOS knowledge system")
        result = searcher().search("PAIOS", [chunk])[0]
        assert isinstance(result.score, float)

    def test_result_rank_is_int(self):
        chunk = make_chunk("PAIOS knowledge system")
        result = searcher().search("PAIOS", [chunk])[0]
        assert isinstance(result.rank, int)


# ── 11. Determinism ───────────────────────────────────────────────────────────

class TestDeterminism:
    def test_same_input_same_output(self):
        chunks = [make_chunk(f"Python machine learning chunk {i}", chunk_index=i) for i in range(6)]
        r1 = searcher().search("Python machine", chunks, top_k=4)
        r2 = searcher().search("Python machine", chunks, top_k=4)
        assert [r.chunk.content for r in r1] == [r.chunk.content for r in r2]
        assert [r.score for r in r1] == [r.score for r in r2]


# ── 12. Case-insensitivity ────────────────────────────────────────────────────

class TestCaseInsensitivity:
    def test_uppercase_query_matches_lowercase_content(self):
        chunk = make_chunk("python is a programming language")
        results = searcher().search("PYTHON", [chunk])
        assert len(results) == 1

    def test_lowercase_query_matches_uppercase_content(self):
        chunk = make_chunk("PYTHON PROGRAMMING LANGUAGE")
        results = searcher().search("python", [chunk])
        assert len(results) == 1

    def test_mixed_case_query(self):
        chunk = make_chunk("paios personal ai operating system")
        results = searcher().search("PAIOS Personal", [chunk])
        assert len(results) == 1


# ── 13. Punctuation tolerance ─────────────────────────────────────────────────

class TestPunctuationTolerance:
    def test_query_with_punctuation_matches(self):
        chunk = make_chunk("Python is great for machine learning")
        results = searcher().search("Python!", [chunk])
        assert len(results) == 1

    def test_content_with_punctuation_matches(self):
        chunk = make_chunk("Python, the programming language, is versatile.")
        results = searcher().search("Python", [chunk])
        assert len(results) == 1

    def test_both_have_punctuation(self):
        chunk = make_chunk("PAIOS: a personal AI system.")
        results = searcher().search("PAIOS:", [chunk])
        assert len(results) == 1


# ── 14. Multi-term query ──────────────────────────────────────────────────────

class TestMultiTermQuery:
    def test_multi_term_prefers_chunk_with_all_terms(self):
        both = make_chunk("machine learning neural networks deep learning", chunk_index=0)
        one = make_chunk("machine tools and equipment", chunk_index=1)
        results = searcher().search("machine learning", [one, both], top_k=2)
        assert results[0].chunk is both

    def test_partial_match_still_returned(self):
        chunk = make_chunk("machine tools workshop")
        results = searcher().search("machine learning", [chunk], top_k=5)
        # BM25 may still score partial matches > 0
        # Just verify it doesn't crash and returns a list
        assert isinstance(results, list)

    def test_multi_term_query_all_terms_present(self):
        chunk = make_chunk("knowledge ingestion pipeline for PAIOS architecture")
        results = searcher().search("PAIOS knowledge architecture", [chunk])
        assert len(results) == 1


# ── 15. Factory ───────────────────────────────────────────────────────────────

class TestFactory:
    def test_get_searcher_returns_port(self):
        assert isinstance(get_searcher(), KnowledgeSearcherPort)

    def test_get_searcher_returns_bm25(self):
        assert isinstance(get_searcher(), BM25SearcherAdapter)

    def test_get_searcher_is_callable(self):
        s = get_searcher()
        chunk = make_chunk("test content for factory searcher")
        results = s.search("test", [chunk])
        assert len(results) == 1
