"""
observability/logger.py — PAIOS structured logging layer.

Provides JSON logs to file + optional pretty console output.
Every log entry gets a correlation_id so you can trace one request
through every layer of the system.

This satisfies FR-C-05 and FR-C-07 from the SRS.
"""

import logging
import sys
import uuid
from contextvars import ContextVar
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import structlog

# ── Correlation ID context variable ─────────────────────────────────────────
# Set once per request; all log calls in that request inherit the same ID.
_correlation_id: ContextVar[str] = ContextVar("correlation_id", default="")


def new_correlation_id() -> str:
    """Generate a fresh correlation ID and bind it to the current context."""
    cid = uuid.uuid4().hex[:12]
    _correlation_id.set(cid)
    return cid


def get_correlation_id() -> str:
    """Return the current context's correlation ID, or empty string if unset."""
    return _correlation_id.get()


# ── Structlog processors ─────────────────────────────────────────────────────

def _add_correlation_id(
    logger: Any, method: str, event_dict: dict[str, Any]
) -> dict[str, Any]:
    """Inject the current correlation ID into every log entry."""
    cid = get_correlation_id()
    if cid:
        event_dict["correlation_id"] = cid
    return event_dict


def _add_timestamp(
    logger: Any, method: str, event_dict: dict[str, Any]
) -> dict[str, Any]:
    """Add an ISO-8601 UTC timestamp."""
    event_dict["timestamp"] = datetime.now(timezone.utc).isoformat()
    return event_dict


# ── Setup function ───────────────────────────────────────────────────────────

def configure_logging(
    level: str = "INFO",
    console: bool = True,
    log_dir: Path | None = None,
) -> None:
    """
    Configure structlog for the entire application.

    Call this ONCE at application startup, before any loggers are created.

    Args:
        level:    Python logging level string (DEBUG, INFO, WARNING, ERROR).
        console:  If True, also emit pretty-printed logs to stdout.
        log_dir:  Directory to write JSON log files into. If None, file
                  logging is disabled (useful in tests).
    """
    shared_processors: list[Any] = [
        structlog.stdlib.add_log_level,
        structlog.stdlib.add_logger_name,
        _add_timestamp,
        _add_correlation_id,
        structlog.stdlib.PositionalArgumentsFormatter(),
        structlog.processors.StackInfoRenderer(),
        structlog.processors.format_exc_info,
    ]

    # File handler — JSON, one object per line
    handlers: list[logging.Handler] = []

    if log_dir is not None:
        log_dir.mkdir(parents=True, exist_ok=True)
        log_file = log_dir / f"paios-{datetime.now(timezone.utc).strftime('%Y%m%d')}.jsonl"
        file_handler = logging.FileHandler(log_file, encoding="utf-8")
        file_handler.setLevel(level)
        handlers.append(file_handler)

    if console:
        console_handler = logging.StreamHandler(sys.stdout)
        console_handler.setLevel(level)
        handlers.append(console_handler)

    # Configure stdlib logging (structlog delegates to it)
    logging.basicConfig(
        level=level,
        handlers=handlers,
        format="%(message)s",  # structlog owns formatting
    )

    # Structlog configuration
    structlog.configure(
        processors=[
            *shared_processors,
            structlog.stdlib.ProcessorFormatter.wrap_for_formatter,
        ],
        logger_factory=structlog.stdlib.LoggerFactory(),
        wrapper_class=structlog.stdlib.BoundLogger,
        cache_logger_on_first_use=True,
    )

    # Formatter for stdlib handlers
    formatter = structlog.stdlib.ProcessorFormatter(
        processor=structlog.processors.JSONRenderer(),
        foreign_pre_chain=shared_processors,
    )
    for handler in handlers:
        handler.setFormatter(formatter)


# ── Logger factory ───────────────────────────────────────────────────────────

def get_logger(name: str) -> structlog.stdlib.BoundLogger:
    """
    Get a named, structured logger.

    Usage:
        log = get_logger(__name__)
        log.info("llm_call_complete", model="qwen", latency_ms=342, tokens=150)
    """
    return structlog.get_logger(name)  # type: ignore[return-value]


# ── Convenience audit logger ─────────────────────────────────────────────────

class AuditLogger:
    """
    Append-only audit log for tool calls and LLM interactions.

    The SRS requires every tool execution and LLM call to be logged
    with inputs and outputs. This class standardises those entries.
    """

    def __init__(self) -> None:
        self._log = get_logger("paios.audit")

    def llm_call(
        self,
        *,
        model: str,
        prompt_tokens: int,
        completion_tokens: int,
        latency_ms: float,
        agent: str | None = None,
    ) -> None:
        """Record a completed LLM API call (FR-C-05)."""
        self._log.info(
            "llm_call",
            model=model,
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            total_tokens=prompt_tokens + completion_tokens,
            latency_ms=round(latency_ms, 2),
            agent=agent,
        )

    def tool_call(
        self,
        *,
        tool_name: str,
        inputs: dict[str, Any],
        result: Any,
        success: bool,
        agent: str | None = None,
    ) -> None:
        """Record a tool execution (required by safety architecture)."""
        self._log.info(
            "tool_call",
            tool_name=tool_name,
            inputs=inputs,
            result=str(result)[:500],  # cap long outputs
            success=success,
            agent=agent,
        )

    def session_start(self, *, user: str) -> None:
        """Record the start of a user session."""
        self._log.info("session_start", user=user)

    def session_end(self, *, user: str, turns: int) -> None:
        """Record the end of a user session."""
        self._log.info("session_end", user=user, turns=turns)


# Module-level singleton
audit = AuditLogger()
