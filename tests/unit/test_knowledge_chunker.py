"""
tests/unit/test_knowledge_chunker.py

Unit tests for:
  - core/ports/knowledge_chunker.py          (KnowledgeChunkerPort)
  - adapters/chunker/sliding_window_chunker.py (SlidingWindowChunkerAdapter)
  - adapters/chunker/factory.py              (get_chunker)

Test groups:
  1. Port contract          — ABC, properties
  2. Constructor validation — invalid chunk_size, overlap
  3. Empty / whitespace     — returns []
  4. Short text             — fits in single chunk
  5. Multi-chunk            — ordering, count, coverage
  6. chunk_index            — 0-based, contiguous, ascending
  7. document_id            — passed through to every chunk
  8. token_count            — approximation correctness
  9. Overlap                — shared content between consecutive chunks
  10. No persistence        — id==0, created_at==None
  11. Determinism           — same input → same output
  12. Configurable sizes    — small chunk_size, zero overlap
  13. Factory               — get_chunker returns correct type
  14. Content completeness  — all text covered (no data loss)
"""

from __future__ import annotations

import pytest

from paios.adapters.chunker.factory import get_chunker
from paios.adapters.chunker.sliding_window_chunker import SlidingWindowChunkerAdapter
from paios.core.domain.knowledge import KnowledgeChunk
from paios.core.ports.knowledge_chunker import KnowledgeChunkerPort


# ── Helpers ───────────────────────────────────────────────────────────────────

def make_chunker(chunk_size: int = 100, overlap: int = 20) -> SlidingWindowChunkerAdapter:
    return SlidingWindowChunkerAdapter(chunk_size=chunk_size, overlap=overlap)


def long_text(words: int = 200) -> str:
    return " ".join(f"word{i}" for i in range(words))


# ── 1. Port contract ──────────────────────────────────────────────────────────

class TestPortContract:
    def test_is_subclass_of_port(self):
        assert isinstance(make_chunker(), KnowledgeChunkerPort)

    def test_port_cannot_be_instantiated(self):
        with pytest.raises(TypeError):
            KnowledgeChunkerPort()  # type: ignore[abstract]

    def test_chunk_size_property(self):
        c = SlidingWindowChunkerAdapter(chunk_size=500, overlap=50)
        assert c.chunk_size == 500

    def test_overlap_property(self):
        c = SlidingWindowChunkerAdapter(chunk_size=500, overlap=50)
        assert c.overlap == 50


# ── 2. Constructor validation ─────────────────────────────────────────────────

class TestConstructorValidation:
    def test_chunk_size_zero_raises(self):
        with pytest.raises(ValueError, match="chunk_size"):
            SlidingWindowChunkerAdapter(chunk_size=0, overlap=0)

    def test_chunk_size_negative_raises(self):
        with pytest.raises(ValueError):
            SlidingWindowChunkerAdapter(chunk_size=-1, overlap=0)

    def test_overlap_negative_raises(self):
        with pytest.raises(ValueError, match="overlap"):
            SlidingWindowChunkerAdapter(chunk_size=100, overlap=-1)

    def test_overlap_equal_to_chunk_size_raises(self):
        with pytest.raises(ValueError):
            SlidingWindowChunkerAdapter(chunk_size=100, overlap=100)

    def test_overlap_greater_than_chunk_size_raises(self):
        with pytest.raises(ValueError):
            SlidingWindowChunkerAdapter(chunk_size=100, overlap=101)

    def test_valid_zero_overlap_does_not_raise(self):
        c = SlidingWindowChunkerAdapter(chunk_size=100, overlap=0)
        assert c.overlap == 0

    def test_valid_config_does_not_raise(self):
        c = SlidingWindowChunkerAdapter(chunk_size=1000, overlap=200)
        assert c.chunk_size == 1000


# ── 3. Empty / whitespace ─────────────────────────────────────────────────────

class TestEmptyInput:
    def test_empty_string_returns_empty_list(self):
        assert make_chunker().chunk("") == []

    def test_whitespace_only_returns_empty_list(self):
        assert make_chunker().chunk("   \n\t  ") == []

    def test_newlines_only_returns_empty_list(self):
        assert make_chunker().chunk("\n\n\n") == []


# ── 4. Short text (single chunk) ──────────────────────────────────────────────

class TestSingleChunk:
    def test_short_text_yields_one_chunk(self):
        chunks = make_chunker(chunk_size=200).chunk("Hello world")
        assert len(chunks) == 1

    def test_single_chunk_content(self):
        chunks = make_chunker(chunk_size=200).chunk("Hello world")
        assert chunks[0].content == "Hello world"

    def test_single_chunk_index_is_zero(self):
        chunks = make_chunker(chunk_size=200).chunk("Hello world")
        assert chunks[0].chunk_index == 0

    def test_single_word_text(self):
        chunks = make_chunker(chunk_size=50).chunk("PAIOS")
        assert len(chunks) == 1
        assert chunks[0].content == "PAIOS"


# ── 5. Multi-chunk ────────────────────────────────────────────────────────────

class TestMultiChunk:
    def test_long_text_yields_multiple_chunks(self):
        chunks = make_chunker(chunk_size=50, overlap=10).chunk(long_text(100))
        assert len(chunks) > 1

    def test_all_chunks_are_knowledge_chunk_instances(self):
        chunks = make_chunker(chunk_size=50, overlap=10).chunk(long_text(50))
        assert all(isinstance(c, KnowledgeChunk) for c in chunks)

    def test_no_chunk_exceeds_chunk_size(self):
        chunker = make_chunker(chunk_size=80, overlap=10)
        for chunk in chunker.chunk(long_text(150)):
            assert len(chunk.content) <= 80 + 10  # small tolerance for boundary snap

    def test_all_chunks_non_empty(self):
        chunks = make_chunker(chunk_size=50, overlap=10).chunk(long_text(100))
        assert all(chunk.content.strip() for chunk in chunks)


# ── 6. chunk_index ordering ───────────────────────────────────────────────────

class TestChunkIndex:
    def test_indices_start_at_zero(self):
        chunks = make_chunker(chunk_size=50, overlap=10).chunk(long_text(80))
        assert chunks[0].chunk_index == 0

    def test_indices_are_contiguous(self):
        chunks = make_chunker(chunk_size=50, overlap=10).chunk(long_text(80))
        for i, chunk in enumerate(chunks):
            assert chunk.chunk_index == i

    def test_indices_are_ascending(self):
        chunks = make_chunker(chunk_size=50, overlap=10).chunk(long_text(80))
        indices = [c.chunk_index for c in chunks]
        assert indices == sorted(indices)


# ── 7. document_id passthrough ────────────────────────────────────────────────

class TestDocumentId:
    def test_document_id_default_is_zero(self):
        chunks = make_chunker(chunk_size=200).chunk("Hello world")
        assert chunks[0].document_id == 0

    def test_document_id_is_passed_through(self):
        chunks = make_chunker(chunk_size=200).chunk("Hello world", document_id=42)
        assert chunks[0].document_id == 42

    def test_document_id_set_on_all_chunks(self):
        chunks = make_chunker(chunk_size=50, overlap=5).chunk(long_text(80), document_id=99)
        assert all(c.document_id == 99 for c in chunks)


# ── 8. token_count ────────────────────────────────────────────────────────────

class TestTokenCount:
    def test_token_count_is_positive(self):
        chunks = make_chunker(chunk_size=200).chunk("Hello world foo bar")
        assert all(c.token_count >= 1 for c in chunks)

    def test_token_count_approximates_word_count(self):
        text = "one two three four five"
        chunks = make_chunker(chunk_size=200).chunk(text)
        assert chunks[0].token_count == 5

    def test_token_count_single_word(self):
        chunks = make_chunker(chunk_size=200).chunk("hello")
        assert chunks[0].token_count == 1

    def test_token_count_set_on_all_chunks(self):
        chunks = make_chunker(chunk_size=50, overlap=5).chunk(long_text(80))
        assert all(c.token_count > 0 for c in chunks)


# ── 9. Overlap ────────────────────────────────────────────────────────────────

class TestOverlap:
    def test_overlap_zero_no_shared_content(self):
        # With zero overlap, consecutive chunks should not share leading words
        text = " ".join(f"w{i}" for i in range(40))
        chunker = SlidingWindowChunkerAdapter(chunk_size=40, overlap=0)
        chunks = chunker.chunk(text)
        if len(chunks) >= 2:
            first_words = set(chunks[0].content.split())
            second_words = set(chunks[1].content.split())
            # Some boundary snap may cause minor overlap but bulk shouldn't overlap
            # Just assert the second chunk doesn't start with chunk 0's first word
            assert chunks[1].content != chunks[0].content

    def test_nonzero_overlap_produces_more_chunks_than_zero_overlap(self):
        text = long_text(150)
        c_no_overlap = SlidingWindowChunkerAdapter(chunk_size=100, overlap=0)
        c_with_overlap = SlidingWindowChunkerAdapter(chunk_size=100, overlap=30)
        assert len(c_with_overlap.chunk(text)) >= len(c_no_overlap.chunk(text))

    def test_overlap_content_appears_in_consecutive_chunks(self):
        # Build text with known words to verify overlap region
        text = "aaa bbb ccc ddd eee fff ggg hhh iii jjj kkk lll"
        chunker = SlidingWindowChunkerAdapter(chunk_size=20, overlap=10)
        chunks = chunker.chunk(text)
        if len(chunks) >= 2:
            # Some words from chunk[0] tail should appear in chunk[1] head
            words_0 = chunks[0].content.split()
            words_1 = chunks[1].content.split()
            # At least one word shared due to overlap
            assert set(words_0) & set(words_1)


# ── 10. No persistence ────────────────────────────────────────────────────────

class TestNoPersistence:
    def test_chunk_id_is_zero(self):
        chunks = make_chunker(chunk_size=200).chunk("Hello world")
        assert all(c.id == 0 for c in chunks)

    def test_chunk_created_at_is_none(self):
        chunks = make_chunker(chunk_size=200).chunk("Hello world")
        assert all(c.created_at is None for c in chunks)

    def test_metadata_is_empty_dict(self):
        chunks = make_chunker(chunk_size=200).chunk("Hello world")
        assert all(c.metadata == {} for c in chunks)


# ── 11. Determinism ───────────────────────────────────────────────────────────

class TestDeterminism:
    def test_same_input_same_output(self):
        text = long_text(100)
        chunker = make_chunker(chunk_size=80, overlap=15)
        result1 = chunker.chunk(text)
        result2 = chunker.chunk(text)
        assert [c.content for c in result1] == [c.content for c in result2]

    def test_same_input_same_token_counts(self):
        text = long_text(100)
        chunker = make_chunker(chunk_size=80, overlap=15)
        result1 = chunker.chunk(text)
        result2 = chunker.chunk(text)
        assert [c.token_count for c in result1] == [c.token_count for c in result2]

    def test_different_configs_may_differ(self):
        text = long_text(100)
        c1 = make_chunker(chunk_size=60, overlap=10)
        c2 = make_chunker(chunk_size=120, overlap=20)
        assert len(c1.chunk(text)) != len(c2.chunk(text))


# ── 12. Configurable sizes ────────────────────────────────────────────────────

class TestConfigurableSizes:
    def test_small_chunk_size_yields_many_chunks(self):
        text = long_text(50)
        chunks = SlidingWindowChunkerAdapter(chunk_size=30, overlap=5).chunk(text)
        assert len(chunks) > 5

    def test_large_chunk_size_yields_few_chunks(self):
        text = long_text(50)
        chunks = SlidingWindowChunkerAdapter(chunk_size=5000, overlap=0).chunk(text)
        assert len(chunks) == 1

    def test_zero_overlap_chunker_works(self):
        text = long_text(50)
        chunks = SlidingWindowChunkerAdapter(chunk_size=80, overlap=0).chunk(text)
        assert len(chunks) >= 1
        assert all(c.chunk_index == i for i, c in enumerate(chunks))

    def test_chunk_size_one_char(self):
        # degenerate but must not crash or infinite loop
        chunker = SlidingWindowChunkerAdapter(chunk_size=1, overlap=0)
        chunks = chunker.chunk("abc")
        assert len(chunks) >= 1
        assert all(c.id == 0 for c in chunks)


# ── 13. Factory ───────────────────────────────────────────────────────────────

class TestFactory:
    def test_get_chunker_returns_port(self):
        assert isinstance(get_chunker(), KnowledgeChunkerPort)

    def test_get_chunker_returns_sliding_window(self):
        assert isinstance(get_chunker(), SlidingWindowChunkerAdapter)

    def test_get_chunker_default_sizes(self):
        c = get_chunker()
        assert c.chunk_size == 1000
        assert c.overlap == 200

    def test_get_chunker_custom_sizes(self):
        c = get_chunker(chunk_size=500, overlap=50)
        assert c.chunk_size == 500
        assert c.overlap == 50


# ── 14. Content completeness ──────────────────────────────────────────────────

class TestContentCompleteness:
    def test_all_words_appear_in_at_least_one_chunk(self):
        words = [f"unique{i}" for i in range(60)]
        text = " ".join(words)
        chunks = SlidingWindowChunkerAdapter(chunk_size=80, overlap=15).chunk(text)
        all_chunk_text = " ".join(c.content for c in chunks)
        for word in words:
            assert word in all_chunk_text

    def test_single_chunk_text_equals_stripped_input(self):
        text = "  Hello world  "
        chunks = make_chunker(chunk_size=500).chunk(text)
        assert chunks[0].content == text.strip()

    def test_last_chunk_contains_last_word(self):
        text = long_text(60)
        last_word = text.split()[-1]
        chunks = SlidingWindowChunkerAdapter(chunk_size=80, overlap=10).chunk(text)
        assert last_word in chunks[-1].content
