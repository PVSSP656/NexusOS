"""
core/ports/llm_provider.py — Abstract LLM provider interface.

This is the architectural firewall between agents/business logic and the
concrete LLM implementation (LM Studio, OpenAI, Anthropic, etc.).

Any code that needs to call an LLM imports this interface.
No code outside of adapters/llm/ should import from the openai package.
"""

from abc import ABC, abstractmethod
from dataclasses import dataclass, field


@dataclass
class Message:
    """
    A single message in a conversation.

    Mirrors the OpenAI message format but is our own type —
    no dependency on the openai SDK leaks into core business logic.
    """

    role: str  # "system" | "user" | "assistant"
    content: str

    def to_dict(self) -> dict[str, str]:
        """Serialise to the dict format expected by OpenAI-compatible APIs."""
        return {"role": self.role, "content": self.content}


@dataclass
class LLMResponse:
    """
    The result of a single LLM completion call.

    All fields are captured to satisfy FR-C-05 (every LLM call must be
    logged with prompt tokens, completion tokens, latency, and model used).
    """

    content: str
    model: str
    prompt_tokens: int
    completion_tokens: int
    latency_ms: float

    @property
    def total_tokens(self) -> int:
        return self.prompt_tokens + self.completion_tokens

    def __repr__(self) -> str:
        return (
            f"LLMResponse(model={self.model!r}, "
            f"tokens={self.total_tokens}, "
            f"latency_ms={self.latency_ms:.0f})"
        )


@dataclass
class ConversationHistory:
    """
    Manages a rolling window of conversation messages (FR-C-04).

    Keeps up to `max_turns` user+assistant pairs so the context window
    does not grow unbounded. The system message is always preserved.
    """

    max_turns: int = 20
    messages: list[Message] = field(default_factory=list)
    _system_message: Message | None = field(default=None, repr=False)

    def set_system(self, content: str) -> None:
        """Set or replace the system message."""
        self._system_message = Message(role="system", content=content)

    def add_user(self, content: str) -> None:
        """Append a user message and prune if needed."""
        self.messages.append(Message(role="user", content=content))
        self._prune()

    def add_assistant(self, content: str) -> None:
        """Append an assistant message."""
        self.messages.append(Message(role="assistant", content=content))

    def _prune(self) -> None:
        """
        Keep at most max_turns * 2 messages (each turn = 1 user + 1 assistant).
        Removes from the front to preserve the most recent context.
        """
        max_messages = self.max_turns * 2
        if len(self.messages) > max_messages:
            self.messages = self.messages[-max_messages:]

    def to_api_messages(self) -> list[dict[str, str]]:
        """Serialise to the list-of-dicts format for OpenAI-compatible APIs."""
        result: list[dict[str, str]] = []
        if self._system_message:
            result.append(self._system_message.to_dict())
        result.extend(m.to_dict() for m in self.messages)
        return result

    def clear(self) -> None:
        """Reset conversation, preserving the system message."""
        self.messages.clear()

    @property
    def turn_count(self) -> int:
        """Number of complete user→assistant turns."""
        return len(self.messages) // 2


class LLMProvider(ABC):
    """
    Abstract interface for any LLM backend.

    Implement this class in adapters/llm/ for each provider.
    Agents and orchestrators depend only on this interface.
    """

    @abstractmethod
    async def complete(
        self,
        messages: list[Message],
        system: str = "",
        temperature: float | None = None,
        max_tokens: int | None = None,
    ) -> LLMResponse:
        """
        Send a list of messages to the LLM and return the response.

        Args:
            messages:    Conversation history (user/assistant pairs).
            system:      Optional system message override.
            temperature: Override the default sampling temperature.
            max_tokens:  Override the default max token limit.

        Returns:
            LLMResponse with content, token counts, and latency.
        """
        ...

    @abstractmethod
    async def health_check(self) -> bool:
        """
        Verify the LLM backend is reachable and responding.

        Returns True if the provider is healthy, False otherwise.
        Should not raise — swallow exceptions and return False.
        """
        ...

    @property
    @abstractmethod
    def model_name(self) -> str:
        """The identifier of the currently loaded model."""
        ...
