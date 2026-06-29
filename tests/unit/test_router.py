"""
tests/unit/test_router.py

Unit tests for the Intent Router (Module 2.1).

All tests are pure Python — no LLM, no network, no filesystem.
The router is synchronous and stateless, so every test is a simple
function call with an assertion.

Test structure mirrors what the Orchestrator will rely on:
  - Correct category for known request patterns
  - Correct domain detection
  - Parameter extraction
  - Confidence thresholds
  - Robustness on edge-case inputs
"""

import pytest
from paios.orchestrator.router import (
    IntentRouter,
    IntentCategory,
    Domain,
    RoutedRequest,
)


# ── Fixture ───────────────────────────────────────────────────────────────────

@pytest.fixture
def router() -> IntentRouter:
    """A fresh IntentRouter for each test."""
    return IntentRouter()


# ── Contract tests (what the Orchestrator depends on) ────────────────────────

class TestRoutedRequestContract:
    """The RoutedRequest shape must never change without a migration plan."""

    def test_route_always_returns_routed_request(self, router: IntentRouter) -> None:
        result = router.route("hello")
        assert isinstance(result, RoutedRequest)

    def test_routed_request_carries_original_text(self, router: IntentRouter) -> None:
        text = "What is my study streak?"
        result = router.route(text)
        assert result.text == text

    def test_category_is_intent_category_enum(self, router: IntentRouter) -> None:
        result = router.route("hello")
        assert isinstance(result.category, IntentCategory)

    def test_domain_is_domain_enum(self, router: IntentRouter) -> None:
        result = router.route("hello")
        assert isinstance(result.domain, Domain)

    def test_confidence_is_float_between_0_and_1(self, router: IntentRouter) -> None:
        for text in ["streak", "build a study plan", "explain eigenvalues", ""]:
            result = router.route(text)
            assert 0.0 <= result.confidence <= 1.0

    def test_parameters_is_dict(self, router: IntentRouter) -> None:
        result = router.route("explain linear algebra")
        assert isinstance(result.parameters, dict)

    def test_matched_rule_is_str(self, router: IntentRouter) -> None:
        result = router.route("hello")
        assert isinstance(result.matched_rule, str)

    def test_convenience_predicates_are_mutually_exclusive(self, router: IntentRouter) -> None:
        for text in ["study streak", "build a study plan", "explain eigenvalues"]:
            r = router.route(text)
            flags = [r.is_direct(), r.is_single_agent(), r.is_multi_step()]
            assert sum(flags) == 1, f"Expected exactly one True for {text!r}: {flags}"


# ── DIRECT_QUERY classification ───────────────────────────────────────────────

class TestDirectQueryClassification:
    """Requests that should be serviced without an LLM call."""

    @pytest.mark.parametrize("text", [
        "what's my study streak?",
        "show my streak",
        "how many lectures left",
        "lectures remaining",
        "lectures completed so far",
        "how many problems did i do",
        "what's my mock score",
        "show weak topics",
        "weak topic list",
        "show my formula notebook",
        "show mistakes",
        "today's plan",
        "what's my current phase",
        "jam phase status",
        "show progress",
        "what did i study today",
        "last session summary",
        "study history",
        "server status",
        "which model is loaded",
        "what model are you using",
        "what does this code do",
        "explain this code",
    ])
    def test_classified_as_direct_query(self, router: IntentRouter, text: str) -> None:
        result = router.route(text)
        assert result.category is IntentCategory.DIRECT_QUERY, (
            f"Expected DIRECT_QUERY for {text!r}, got {result.category.name}"
        )

    def test_direct_query_confidence_is_high(self, router: IntentRouter) -> None:
        result = router.route("what's my study streak?")
        assert result.confidence >= 0.85

    def test_direct_query_matched_rule_starts_with_direct(self, router: IntentRouter) -> None:
        result = router.route("show weak topics")
        assert result.matched_rule.startswith("direct:")


# ── MULTI_STEP classification ─────────────────────────────────────────────────

class TestMultiStepClassification:
    """Requests that require the Planner to decompose into task sequences."""

    @pytest.mark.parametrize("text", [
        "build a study plan for next week",
        "create a study plan",
        "generate a study plan for july",
        "plan my week",
        "plan next week's sessions",
        "analyse my mock tests and identify weak areas",
        "analyze all mock results",
        "review all my mistakes and find patterns",
        "identify weak topics from my DPP history",
        "prepare a full revision schedule",
        "make a schedule for phase 2",
        "automate my daily study session startup",
        "refactor the study module",
        "implement a new tracking feature",
    ])
    def test_classified_as_multi_step(self, router: IntentRouter, text: str) -> None:
        result = router.route(text)
        assert result.category is IntentCategory.MULTI_STEP, (
            f"Expected MULTI_STEP for {text!r}, got {result.category.name}"
        )

    def test_multi_step_confidence_is_high(self, router: IntentRouter) -> None:
        result = router.route("build a study plan for next week")
        assert result.confidence >= 0.85

    def test_multi_step_matched_rule_starts_with_multi(self, router: IntentRouter) -> None:
        result = router.route("build a study plan")
        assert result.matched_rule.startswith("multi:")


# ── SINGLE_AGENT classification ───────────────────────────────────────────────

class TestSingleAgentClassification:
    """Requests that need one agent + one LLM call but no planning."""

    @pytest.mark.parametrize("text", [
        "explain eigenvalues to me",
        "what is a subgroup?",
        "help me understand continuity",
        "add this mistake to my notebook",
        "summarise what i learned today",
        "give me 5 practice problems on cosets",
        "how do i approach this integral?",
        "quiz me on linear algebra",
        "hello",
        "what can you do?",
    ])
    def test_classified_as_single_agent(self, router: IntentRouter, text: str) -> None:
        result = router.route(text)
        assert result.category is IntentCategory.SINGLE_AGENT, (
            f"Expected SINGLE_AGENT for {text!r}, got {result.category.name}"
        )


# ── Domain detection ──────────────────────────────────────────────────────────

class TestDomainDetection:
    """The domain must match the subject matter of the request."""

    @pytest.mark.parametrize("text,expected_domain", [
        ("what's my study streak?", Domain.STUDY),
        ("how many lectures left in linear algebra?", Domain.STUDY),
        ("explain group theory concepts", Domain.STUDY),
        ("show my mock score", Domain.STUDY),
        ("add to my mistake notebook", Domain.STUDY),
        ("is lm studio running?", Domain.SYSTEM),
        ("server status", Domain.SYSTEM),
        ("what model is loaded?", Domain.SYSTEM),
        ("explain this python function", Domain.CODING),
        ("help me debug this numpy error", Domain.CODING),
        ("what is 2 + 2", Domain.GENERAL),
        ("hello there", Domain.GENERAL),
    ])
    def test_domain_detection(
        self, router: IntentRouter, text: str, expected_domain: Domain
    ) -> None:
        result = router.route(text)
        assert result.domain is expected_domain, (
            f"Expected domain {expected_domain.value} for {text!r}, "
            f"got {result.domain.value}"
        )

    def test_study_direct_query_has_study_domain(self, router: IntentRouter) -> None:
        result = router.route("show weak topics")
        assert result.domain is Domain.STUDY

    def test_system_direct_query_has_system_domain(self, router: IntentRouter) -> None:
        result = router.route("server status")
        assert result.domain is Domain.SYSTEM


# ── Parameter extraction ──────────────────────────────────────────────────────

class TestParameterExtraction:
    """Named entities extracted from text must be available to the Orchestrator."""

    def test_subject_linear_algebra_extracted(self, router: IntentRouter) -> None:
        result = router.route("how many lectures left in linear algebra")
        assert "subject" in result.parameters
        assert result.parameters["subject"].lower() == "linear algebra"

    def test_subject_group_theory_extracted(self, router: IntentRouter) -> None:
        result = router.route("show progress in group theory")
        assert result.parameters.get("subject", "").lower() == "group theory"

    def test_subject_abbreviation_la_extracted(self, router: IntentRouter) -> None:
        result = router.route("lectures remaining in LA")
        assert result.parameters.get("subject", "").lower() == "la"

    def test_count_extracted_from_give_me(self, router: IntentRouter) -> None:
        result = router.route("give me 5 practice problems")
        assert result.parameters.get("count") == "5"

    def test_count_extracted_from_last(self, router: IntentRouter) -> None:
        result = router.route("show last 3 sessions")
        assert result.parameters.get("count") == "3"

    def test_phase_number_extracted(self, router: IntentRouter) -> None:
        result = router.route("what is the target for phase 2?")
        assert result.parameters.get("phase") == "2"

    def test_no_parameters_on_bare_query(self, router: IntentRouter) -> None:
        result = router.route("hello")
        # Parameters may be empty or only contain irrelevant matches — no crash
        assert isinstance(result.parameters, dict)


# ── Edge cases ────────────────────────────────────────────────────────────────

class TestEdgeCases:
    """The router must never crash and must always return a valid RoutedRequest."""

    def test_empty_string(self, router: IntentRouter) -> None:
        result = router.route("")
        assert isinstance(result, RoutedRequest)
        assert result.category is IntentCategory.DIRECT_QUERY  # fast-exit path
        assert result.matched_rule == "empty_input"

    def test_whitespace_only(self, router: IntentRouter) -> None:
        result = router.route("   \t\n  ")
        assert isinstance(result, RoutedRequest)

    def test_very_long_input(self, router: IntentRouter) -> None:
        text = "explain " + "eigenvalue " * 500
        result = router.route(text)
        assert isinstance(result, RoutedRequest)

    def test_input_with_special_characters(self, router: IntentRouter) -> None:
        result = router.route("what's my streak??? 😅🔥")
        assert isinstance(result, RoutedRequest)

    def test_input_with_numbers_only(self, router: IntentRouter) -> None:
        result = router.route("12345")
        assert isinstance(result, RoutedRequest)

    def test_mixed_case_is_normalised(self, router: IntentRouter) -> None:
        lower = router.route("study streak")
        upper = router.route("STUDY STREAK")
        mixed = router.route("Study Streak")
        assert lower.category == upper.category == mixed.category

    def test_router_is_stateless(self, router: IntentRouter) -> None:
        """Calling route() multiple times must not affect subsequent results."""
        router.route("build a study plan")
        router.route("hello world")
        result = router.route("study streak")
        assert result.category is IntentCategory.DIRECT_QUERY

    def test_route_does_not_mutate_input(self, router: IntentRouter) -> None:
        text = "What's my study streak?"
        original = text
        router.route(text)
        assert text == original


# ── Confidence ordering ───────────────────────────────────────────────────────

class TestConfidenceOrdering:
    """
    Keyword matches should be more confident than domain-only fallbacks,
    which should be more confident than the bare GENERAL default.
    """

    def test_keyword_match_more_confident_than_domain_fallback(
        self, router: IntentRouter
    ) -> None:
        keyword_match = router.route("study streak")          # direct keyword hit
        domain_fallback = router.route("explain eigenvalues") # domain keyword only
        assert keyword_match.confidence >= domain_fallback.confidence

    def test_domain_fallback_more_confident_than_general(
        self, router: IntentRouter
    ) -> None:
        domain_result = router.route("explain eigenvalues")   # STUDY domain
        general_result = router.route("hello")                # GENERAL
        assert domain_result.confidence >= general_result.confidence


# ── Knowledge routing tests ───────────────────────────────────────────────────

class TestKnowledgeRouting:
    """
    ingest / search-knowledge inputs must route to
    SINGLE_AGENT + Domain.KNOWLEDGE so the Orchestrator dispatches to
    KnowledgeAgent rather than the raw LLM.
    """

    @pytest.mark.parametrize("text", [
        "ingest notes.txt",
        "ingest /home/user/docs/lecture.pdf",
        "ingest   some_file.md",
        "INGEST notes.txt",          # case-insensitive
    ])
    def test_ingest_routes_to_knowledge_domain(self, router: IntentRouter, text: str) -> None:
        result = router.route(text)
        assert result.domain is Domain.KNOWLEDGE, (
            f"Expected Domain.KNOWLEDGE for {text!r}, got {result.domain}"
        )

    @pytest.mark.parametrize("text", [
        "ingest notes.txt",
        "ingest /home/user/docs/lecture.pdf",
    ])
    def test_ingest_routes_to_single_agent(self, router: IntentRouter, text: str) -> None:
        result = router.route(text)
        assert result.category is IntentCategory.SINGLE_AGENT, (
            f"Expected SINGLE_AGENT for {text!r}, got {result.category}"
        )

    def test_ingest_matched_rule_is_knowledge(self, router: IntentRouter) -> None:
        result = router.route("ingest notes.txt")
        assert result.matched_rule.startswith("knowledge:"), (
            f"Expected matched_rule starting with 'knowledge:', got {result.matched_rule!r}"
        )

    def test_ingest_no_path_routes_to_knowledge(self, router: IntentRouter) -> None:
        """Bare 'ingest' (no path) still goes to KnowledgeAgent for error handling."""
        result = router.route("ingest")
        assert result.domain is Domain.KNOWLEDGE
        assert result.category is IntentCategory.SINGLE_AGENT

    @pytest.mark.parametrize("text", [
        "search knowledge base for eigenvalues",
        "knowledge base",
        "find in my notes",
        "find in notes",
        "look up integration by parts",
        "lookup cosets",
        "retrieve from notes",
        "retrieve from my knowledge",
    ])
    def test_knowledge_queries_route_to_knowledge_domain(
        self, router: IntentRouter, text: str
    ) -> None:
        result = router.route(text)
        assert result.domain is Domain.KNOWLEDGE, (
            f"Expected Domain.KNOWLEDGE for {text!r}, got {result.domain}"
        )
        assert result.category is IntentCategory.SINGLE_AGENT

    def test_knowledge_routing_confidence_is_high(self, router: IntentRouter) -> None:
        """Knowledge rules must fire at keyword-match confidence (0.92)."""
        result = router.route("ingest notes.txt")
        assert result.confidence >= 0.90

    def test_non_knowledge_input_does_not_route_to_knowledge(
        self, router: IntentRouter
    ) -> None:
        """A plain question must not be mis-classified as KNOWLEDGE."""
        result = router.route("explain eigenvalues")
        assert result.domain is not Domain.KNOWLEDGE


class TestCodingKeywordWordBoundary:
    """
    Coding-domain keywords that are substrings of other words must not
    trigger a false CODING classification.

    Regression for: "What is the secret codename in my notes?" being
    mis-classified as Domain.CODING because "code" matched inside "codename".
    """

    @pytest.mark.parametrize("text", [
        "What is the secret codename in my notes?",
        "decode this message",
        "encode the payload",
        "the barcode scanner failed",
        "search my notes for codename",
    ])
    def test_code_substring_does_not_trigger_coding_domain(
        self, router: IntentRouter, text: str
    ) -> None:
        result = router.route(text)
        assert result.domain is not Domain.CODING, (
            f"Expected NOT Domain.CODING for {text!r} but got {result.domain}"
        )

    @pytest.mark.parametrize("text", [
        "debug my python code",
        "write some python code",
        "explain this code",
        "the code is broken",
    ])
    def test_standalone_code_word_still_triggers_coding_domain(
        self, router: IntentRouter, text: str
    ) -> None:
        """The word 'code' alone (with word boundaries) must still → CODING."""
        result = router.route(text)
        assert result.domain is Domain.CODING, (
            f"Expected Domain.CODING for {text!r} but got {result.domain}"
        )


class TestNaturalLanguageNotesRouting:
    """
    Natural-language queries referencing the user's notes must route to
    SINGLE_AGENT + Domain.KNOWLEDGE so KnowledgeAgent handles them.

    Regression for: "What is the secret codename in my notes?" falling
    through to the raw LLM because no _KNOWLEDGE_RULES pattern matched.
    """

    @pytest.mark.parametrize("text", [
        "What is the secret codename in my notes?",
        "What did I write in my notes about France?",
        "is there anything in my notes about eigenvalues?",
        "search my notes for the meeting agenda",
        "search notes for project alpha",
    ])
    def test_notes_query_routes_to_knowledge(
        self, router: IntentRouter, text: str
    ) -> None:
        result = router.route(text)
        assert result.domain is Domain.KNOWLEDGE, (
            f"Expected Domain.KNOWLEDGE for {text!r}, got {result.domain}"
        )
        assert result.category is IntentCategory.SINGLE_AGENT

    @pytest.mark.parametrize("text", [
        "What is the secret codename in my notes?",
        "search my notes for codename",
        "find in my notes: France",
        "what is in my notes about Paris?",
    ])
    def test_notes_query_matched_rule_is_knowledge(
        self, router: IntentRouter, text: str
    ) -> None:
        result = router.route(text)
        assert result.matched_rule.startswith("knowledge:"), (
            f"Expected rule starting with 'knowledge:' for {text!r}, "
            f"got {result.matched_rule!r}"
        )


class TestFileReferenceRouting:
    """
    Queries that reference indexed files/documents by generic terms
    ("mentioned in the file", "in the document", "from the notes") must
    route to SINGLE_AGENT + Domain.KNOWLEDGE.

    Regression for: "What are the projects mentioned in the md file?"
    routing to Domain.GENERAL because no _KNOWLEDGE_RULES pattern matched
    file-reference language, causing the raw LLM to answer without context.
    """

    @pytest.mark.parametrize("text", [
        "What are the projects mentioned in the md file?",
        "What is mentioned in the document?",
        "What topics are mentioned in my notes?",
        "What is in the file?",
        "What is in the document?",
        "from the file, list all items",
        "from the document, what is the summary?",
        "according to my notes, what is the plan?",
    ])
    def test_file_reference_routes_to_knowledge(
        self, router: IntentRouter, text: str
    ) -> None:
        result = router.route(text)
        assert result.domain is Domain.KNOWLEDGE, (
            f"Expected Domain.KNOWLEDGE for {text!r}, got {result.domain}"
        )
        assert result.category is IntentCategory.SINGLE_AGENT

    @pytest.mark.parametrize("text", [
        "What are the projects mentioned in the md file?",
        "What is in the file?",
        "from the document, give me the list",
    ])
    def test_file_reference_rule_is_knowledge_prefixed(
        self, router: IntentRouter, text: str
    ) -> None:
        result = router.route(text)
        assert result.matched_rule.startswith("knowledge:"), (
            f"Expected rule starting with 'knowledge:' for {text!r}, "
            f"got {result.matched_rule!r}"
        )

    @pytest.mark.parametrize("text", [
        "What is machine learning?",
        "explain eigenvalues",
        "build a study plan",
        "debug my python code",
    ])
    def test_generic_questions_do_not_route_to_knowledge(
        self, router: IntentRouter, text: str
    ) -> None:
        """Non-file-reference questions must not be mis-classified as KNOWLEDGE."""
        result = router.route(text)
        assert result.domain is not Domain.KNOWLEDGE, (
            f"Expected NOT Domain.KNOWLEDGE for {text!r} but got {result.domain}"
        )
