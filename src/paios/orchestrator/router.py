"""
orchestrator/router.py — PAIOS Intent Router (Module 2.1).

Classifies incoming text into one of three intent categories without
making an LLM call. The Router is the first layer every request hits.

Categories:
    DIRECT_QUERY  — answered by a DB/tool lookup; no LLM needed
    SINGLE_AGENT  — one agent + one LLM call; no planning required
    MULTI_STEP    — requires the Planner to decompose into task sequences

The Router is stateless and synchronous. It must never call the LLM.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from enum import Enum


# ── Public types ─────────────────────────────────────────────────────────────

class IntentCategory(Enum):
    DIRECT_QUERY = "direct_query"
    SINGLE_AGENT = "single_agent"
    MULTI_STEP = "multi_step"


class Domain(Enum):
    STUDY = "study"
    SYSTEM = "system"
    CODING = "coding"
    GENERAL = "general"
    KNOWLEDGE = "knowledge"


@dataclass
class RoutedRequest:
    """
    The result of routing a single piece of text.

    All fields are populated on every call — never None.
    """

    text: str
    category: IntentCategory
    domain: Domain
    confidence: float
    parameters: dict
    matched_rule: str

    def is_direct(self) -> bool:
        return self.category is IntentCategory.DIRECT_QUERY

    def is_single_agent(self) -> bool:
        return self.category is IntentCategory.SINGLE_AGENT

    def is_multi_step(self) -> bool:
        return self.category is IntentCategory.MULTI_STEP


# ── Rule tables ──────────────────────────────────────────────────────────────
# Each entry: (compiled_regex, matched_rule_name)
# Rules are checked in order; first match wins.

_DIRECT_RULES: list[tuple[re.Pattern[str], str]] = [
    (re.compile(r"\bstreak\b"), "direct:streak"),
    (re.compile(r"\blectures?\s+(left|remaining|completed|done)\b"), "direct:lectures_remaining"),
    (re.compile(r"\bhow\s+many\s+lectures\b"), "direct:lectures_remaining"),
    (re.compile(r"\bhow\s+many\s+problems\s+did\s+i\b"), "direct:problems_done"),
    (re.compile(r"\bmock\s+score\b"), "direct:mock_score"),
    (re.compile(r"\bweak\s+topics?\b"), "direct:weak_topics"),
    (re.compile(r"\bformula\s+notebook\b"), "direct:formula_notebook"),
    (re.compile(r"\bshow\s+mistakes\b"), "direct:mistakes"),
    (re.compile(r"\bmy\s+mistakes\b"), "direct:mistakes"),
    (re.compile(r"\btoday'?s?\s+plan\b"), "direct:daily_plan"),
    (re.compile(r"\bcurrent\s+phase\b"), "direct:phase_status"),
    (re.compile(r"\bjam\s+phase\b"), "direct:phase_status"),
    (re.compile(r"\bphase\s+status\b"), "direct:phase_status"),
    (re.compile(r"\bshow\s+progress\b"), "direct:progress"),
    (re.compile(r"\bmy\s+progress\b"), "direct:progress"),
    (re.compile(r"\bwhat\s+did\s+i\s+study\b"), "direct:study_history"),
    (re.compile(r"\blast\s+session\b"), "direct:study_history"),
    (re.compile(r"\bstudy\s+history\b"), "direct:study_history"),
    (re.compile(r"\bserver\s+status\b"), "direct:server_status"),
    (re.compile(r"\bwhich\s+model\b"), "direct:model_info"),
    (re.compile(r"\bwhat\s+model\b"), "direct:model_info"),
    # "this code" must come before the generic "explain" fallback
    (re.compile(r"\bthis\s+code\b"), "direct:code_explain"),
]

# ── Knowledge rules ───────────────────────────────────────────────────────────
# Checked before MULTI and DIRECT.  Any match → SINGLE_AGENT + Domain.KNOWLEDGE.

_KNOWLEDGE_RULES: list[tuple[re.Pattern[str], str]] = [
    (re.compile(r"^\s*ingest\s+\S"), "knowledge:ingest"),
    (re.compile(r"^\s*ingest\s*$"), "knowledge:ingest_no_path"),
    (re.compile(r"\bsearch\s+knowledge\b"), "knowledge:search"),
    (re.compile(r"\bknowledge\s+base\b"), "knowledge:search"),
    (re.compile(r"\bfind\s+in\s+(my\s+)?notes\b"), "knowledge:search"),
    (re.compile(r"\bin\s+my\s+notes\b"), "knowledge:search"),
    (re.compile(r"\bmy\s+notes\b"), "knowledge:search"),
    (re.compile(r"\bsearch\s+(my\s+)?notes\b"), "knowledge:search"),
    (re.compile(r"\blook\s*up\b"), "knowledge:lookup"),
    (re.compile(r"\bretrieve\s+(from\s+)?(my\s+)?(notes|knowledge|docs?)\b"), "knowledge:retrieve"),
    # ── File / document reference patterns ───────────────────────────────────
    # Catches "mentioned in the md file", "in the document", etc. — queries
    # that reference indexed content without using the word "notes".
    (re.compile(r"\bmentioned\s+in\b"), "knowledge:mentioned_in"),
    (re.compile(r"\bin\s+(the\s+)?(md|txt|pdf|docx?|file|document)\b"), "knowledge:in_file"),
    (re.compile(r"\baccording\s+to\s+(my\s+)?(notes?|file|document)\b"), "knowledge:according_to"),
    (re.compile(r"\bfrom\s+(the\s+)?(notes?|file|document|indexed)\b"), "knowledge:from_doc"),
]

_MULTI_RULES: list[tuple[re.Pattern[str], str]] = [
    (re.compile(r"\b(build|create|generate|make)\s+a?\s*study\s+plan\b"), "multi:study_plan"),
    (re.compile(r"\bplan\s+(my|next)\s+week\b"), "multi:schedule"),
    (re.compile(r"\bplan\s+next\s+week'?s?\b"), "multi:schedule"),
    (re.compile(r"\b(analyse|analyze)\s+(my\s+)?mock\b"), "multi:mock_analysis"),
    (re.compile(r"\b(analyse|analyze)\s+all\b"), "multi:mock_analysis"),
    (re.compile(r"\breview\s+all\s+my\s+mistakes\b"), "multi:mistake_review"),
    (re.compile(r"\bidentify\s+weak\s+topics\b"), "multi:weak_topic_analysis"),
    (re.compile(r"\bprepare\s+a\s+(full\s+)?revision\s+schedule\b"), "multi:schedule"),
    (re.compile(r"\bmake\s+a\s+schedule\b"), "multi:schedule"),
    (re.compile(r"\bautomate\b"), "multi:automation"),
    (re.compile(r"\brefactor\b"), "multi:code_task"),
    (re.compile(r"\bimplement\s+a\b"), "multi:code_task"),
]


# ── Domain keyword sets ──────────────────────────────────────────────────────
# Checked as substrings of the normalised text (longest first to avoid
# shadowing, e.g. "real analysis" before "real").

_SYSTEM_KEYWORDS: tuple[str, ...] = (
    "lm studio", "lmstudio", "server", "model", "running", "loaded",
    "connected", "port", "online", "offline",
)

_CODING_KEYWORDS: tuple[str, ...] = (
    "python", "numpy", "debug", "refactor", "implement", "function",
    "script", "error", "bug", "class", "method",
    # NOTE: "code" intentionally absent — it is a substring of "codename",
    # "decode", "encode", etc.  Use _CODING_WORD_PATTERNS for \b matching.
)
# Patterns that require \b so they don't fire on substrings of other words.
_CODING_WORD_PATTERNS: list[re.Pattern[str]] = [
    re.compile(r"\bcode\b"),
]

_KNOWLEDGE_KEYWORDS: tuple[str, ...] = (
    "ingest", "search knowledge", "knowledge base",
    "find in notes", "find in my notes",
    "in my notes", "my notes",
    "look up", "lookup", "retrieve",
    "what does my notes say",
    "mentioned in", "in the file", "in the document",
    "from the file", "from the document", "from the notes",
    "according to my notes", "according to my file",
)

_STUDY_KEYWORDS: tuple[str, ...] = (
    "linear algebra", "group theory", "real analysis",
    "streak", "lecture", "lectures", "mock", "dpp", "jam",
    "phase", "weak", "formula", "mistake", "revision",
    "subgroup", "eigenvalue", "eigenvalues", "continuity",
    "coset", "cosets", "integral", "notebook", "practice",
    "quiz", "flashcard", "schedule", "plan", "session",
    "score", "progress", "history", "study",
    " la ", "la\b", "\bgt\b", "\bra\b",
)

# Simpler explicit set for keyword-in-text membership check
_STUDY_KW_SET: tuple[str, ...] = (
    "linear algebra", "group theory", "real analysis",
    "streak", "lecture", "lectures", "mock", "dpp", "jam",
    "phase", "weak", "formula", "mistake", "revision",
    "subgroup", "eigenvalue", "eigenvalues", "continuity",
    "coset", "cosets", "integral", "notebook", "practice",
    "quiz", "flashcard", "schedule", "plan", "session",
    "score", "progress", "history", "study",
)

# ── Parameter extraction patterns ────────────────────────────────────────────

_SUBJECT_FULL: dict[str, str] = {
    "linear algebra": "linear algebra",
    "group theory": "group theory",
    "real analysis": "real analysis",
}
_ABBREV_RE = re.compile(r"\b(la|gt|ra)\b")
_COUNT_GIVE_ME_RE = re.compile(r"\bgive\s+me\s+(\d+)\b")
_COUNT_LAST_RE = re.compile(r"\blast\s+(\d+)\b")
_PHASE_RE = re.compile(r"\bphase\s+(\d+)\b")


# ── Confidence levels ─────────────────────────────────────────────────────────
_CONF_KEYWORD_MATCH = 0.92   # direct or multi keyword hit
_CONF_SINGLE_DOMAIN = 0.75   # single-agent with a domain keyword
_CONF_SINGLE_GENERAL = 0.55  # single-agent, no domain detected
_CONF_EMPTY = 1.0            # empty input is unambiguous


# ── Router ───────────────────────────────────────────────────────────────────

class IntentRouter:
    """
    Stateless intent classifier.

    Every call to route() is independent. No instance state is mutated.
    Safe to reuse across requests and threads.
    """

    def route(self, text: str) -> RoutedRequest:
        """
        Classify text and return a RoutedRequest.

        Never raises. Never calls the LLM. Always returns a valid result.
        """
        normalised = text.strip().lower()

        # Fast-exit: empty / whitespace input
        if not normalised:
            return RoutedRequest(
                text=text,
                category=IntentCategory.DIRECT_QUERY,
                domain=Domain.GENERAL,
                confidence=_CONF_EMPTY,
                parameters={},
                matched_rule="empty_input",
            )

        domain = self._detect_domain(normalised)
        parameters = self._extract_parameters(normalised)

        # ── KNOWLEDGE rules (before MULTI — most specific intent) ─────────
        for pattern, rule_name in _KNOWLEDGE_RULES:
            if pattern.search(normalised):
                return RoutedRequest(
                    text=text,
                    category=IntentCategory.SINGLE_AGENT,
                    domain=Domain.KNOWLEDGE,
                    confidence=_CONF_KEYWORD_MATCH,
                    parameters=parameters,
                    matched_rule=rule_name,
                )

        # ── MULTI_STEP rules (checked first — more specific than DIRECT) ──
        for pattern, rule_name in _MULTI_RULES:
            if pattern.search(normalised):
                return RoutedRequest(
                    text=text,
                    category=IntentCategory.MULTI_STEP,
                    domain=domain,
                    confidence=_CONF_KEYWORD_MATCH,
                    parameters=parameters,
                    matched_rule=rule_name,
                )

        # ── DIRECT_QUERY rules ────────────────────────────────────────────
        for pattern, rule_name in _DIRECT_RULES:
            if pattern.search(normalised):
                return RoutedRequest(
                    text=text,
                    category=IntentCategory.DIRECT_QUERY,
                    domain=domain,
                    confidence=_CONF_KEYWORD_MATCH,
                    parameters=parameters,
                    matched_rule=rule_name,
                )

        # ── SINGLE_AGENT fallback ─────────────────────────────────────────
        # Confidence is higher when we at least know the domain.
        conf = (
            _CONF_SINGLE_DOMAIN
            if domain in (Domain.STUDY, Domain.SYSTEM, Domain.CODING, Domain.KNOWLEDGE)
            else _CONF_SINGLE_GENERAL
        )

        return RoutedRequest(
            text=text,
            category=IntentCategory.SINGLE_AGENT,
            domain=domain,
            confidence=conf,
            parameters=parameters,
            matched_rule=f"single:{domain.value}_fallback",
        )

    # ── Private helpers ───────────────────────────────────────────────────

    def _detect_domain(self, normalised: str) -> Domain:
        """Return the most specific domain for the normalised text."""
        # System is checked first — it is narrow and high-precision.
        for kw in _SYSTEM_KEYWORDS:
            if kw in normalised:
                return Domain.SYSTEM

        # Coding — plain keywords checked first, then word-boundary patterns
        # (e.g. "code" must not match inside "codename" or "decode").
        for kw in _CODING_KEYWORDS:
            if kw in normalised:
                return Domain.CODING
        for pat in _CODING_WORD_PATTERNS:
            if pat.search(normalised):
                return Domain.CODING

        # Knowledge domain (ingest / search / retrieve intents).
        for kw in _KNOWLEDGE_KEYWORDS:
            if kw in normalised:
                return Domain.KNOWLEDGE

        # Study domain.
        for kw in _STUDY_KW_SET:
            if kw in normalised:
                return Domain.STUDY

        return Domain.GENERAL

    def _extract_parameters(self, normalised: str) -> dict[str, str]:
        """Extract named entities from the text."""
        params: dict[str, str] = {}

        # Full subject names (multi-word; checked before abbreviations)
        for phrase, canonical in _SUBJECT_FULL.items():
            if phrase in normalised:
                params["subject"] = canonical
                break

        # Single-letter abbreviations only if no full name was found
        if "subject" not in params:
            m = _ABBREV_RE.search(normalised)
            if m:
                params["subject"] = m.group(1)   # already lowercase

        # Count: "give me N ..." or "last N ..."
        m = _COUNT_GIVE_ME_RE.search(normalised)
        if not m:
            m = _COUNT_LAST_RE.search(normalised)
        if m:
            params["count"] = m.group(1)

        # Phase number
        m = _PHASE_RE.search(normalised)
        if m:
            params["phase"] = m.group(1)

        return params


# ── Public alias ──────────────────────────────────────────────────────────────
# ``Router`` is the name the CLI and tests import.  ``IntentRouter`` is kept
# as the canonical class name for backward compatibility with existing tests.

Router = IntentRouter
