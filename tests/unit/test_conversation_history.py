"""
tests/unit/test_conversation_history.py

Tests for the ConversationHistory class in core/ports/llm_provider.py.
No external dependencies required — pure logic tests.
"""

import pytest
from paios.core.ports.llm_provider import ConversationHistory, Message


class TestConversationHistory:
    """Tests for ConversationHistory rolling-window management."""

    def test_empty_history_returns_no_messages(self) -> None:
        h = ConversationHistory(max_turns=5)
        assert h.to_api_messages() == []
        assert h.turn_count == 0

    def test_system_message_is_prepended(self) -> None:
        h = ConversationHistory()
        h.set_system("You are PAIOS.")
        h.add_user("Hello")
        messages = h.to_api_messages()
        assert messages[0] == {"role": "system", "content": "You are PAIOS."}

    def test_user_and_assistant_messages_appear_in_order(self) -> None:
        h = ConversationHistory()
        h.add_user("Hello")
        h.add_assistant("Hi there!")
        msgs = h.to_api_messages()
        assert msgs[0]["role"] == "user"
        assert msgs[1]["role"] == "assistant"

    def test_turn_count_increments_correctly(self) -> None:
        h = ConversationHistory()
        h.add_user("Q1")
        h.add_assistant("A1")
        h.add_user("Q2")
        h.add_assistant("A2")
        assert h.turn_count == 2

    def test_pruning_keeps_most_recent_turns(self) -> None:
        h = ConversationHistory(max_turns=2)  # Keep only 2 turns (4 messages)
        for i in range(5):
            h.add_user(f"Question {i}")
            h.add_assistant(f"Answer {i}")
        messages = h.to_api_messages()
        # Pruning fires on add_user. After 5 complete turns with max_turns=2,
        # the oldest messages are pruned. Early turns must not appear.
        assert len(messages) <= 5
        contents = [m["content"] for m in messages]
        assert "Question 0" not in contents
        assert "Answer 0" not in contents
        assert messages[-1]["content"] == "Answer 4"

    def test_clear_removes_conversation_but_keeps_system(self) -> None:
        h = ConversationHistory()
        h.set_system("System prompt.")
        h.add_user("Hello")
        h.add_assistant("Hi!")
        h.clear()
        messages = h.to_api_messages()
        assert len(messages) == 1
        assert messages[0]["role"] == "system"
        assert h.turn_count == 0

    def test_system_message_can_be_replaced(self) -> None:
        h = ConversationHistory()
        h.set_system("First system.")
        h.set_system("Second system.")
        messages = h.to_api_messages()
        assert messages[0]["content"] == "Second system."

    def test_message_to_dict(self) -> None:
        m = Message(role="user", content="test")
        assert m.to_dict() == {"role": "user", "content": "test"}

    def test_api_messages_without_system(self) -> None:
        h = ConversationHistory()
        h.add_user("Hi")
        msgs = h.to_api_messages()
        assert len(msgs) == 1
        assert msgs[0]["role"] == "user"
