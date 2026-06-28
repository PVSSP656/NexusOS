"""
tests/unit/test_settings.py

Tests for pydantic-settings configuration.
Uses monkeypatching to avoid requiring a real .env file.
"""

import pytest
from unittest.mock import patch


class TestLLMSettings:
    """Test that LLM settings load correct defaults and validate types."""

    def test_default_base_url(self) -> None:
        with patch.dict("os.environ", {}, clear=True):
            # Unset any env vars that might bleed in from the real environment
            from paios.config.settings import LLMSettings
            # pydantic-settings falls back to field defaults when .env is absent
            s = LLMSettings(_env_file=None)  # type: ignore[call-arg]
            assert s.base_url == "http://localhost:1234/v1"

    def test_default_model(self) -> None:
        with patch.dict("os.environ", {}, clear=True):
            from paios.config.settings import LLMSettings
            s = LLMSettings(_env_file=None)  # type: ignore[call-arg]
            assert s.model == "qwen2.5-0.5b-instruct"

    def test_env_var_overrides_default(self) -> None:
        with patch.dict(
            "os.environ",
            {"LM_STUDIO_MODEL": "llama-3-8b", "LM_STUDIO_BASE_URL": "http://localhost:9999/v1"},
        ):
            from paios.config.settings import LLMSettings
            s = LLMSettings(_env_file=None)  # type: ignore[call-arg]
            assert s.model == "llama-3-8b"
            assert s.base_url == "http://localhost:9999/v1"


class TestLLMBehaviourSettings:
    """Test LLM behaviour defaults and bounds."""

    def test_default_temperature(self) -> None:
        with patch.dict("os.environ", {}, clear=True):
            from paios.config.settings import LLMBehaviourSettings
            s = LLMBehaviourSettings(_env_file=None)  # type: ignore[call-arg]
            assert s.temperature == 0.7

    def test_default_max_tokens(self) -> None:
        with patch.dict("os.environ", {}, clear=True):
            from paios.config.settings import LLMBehaviourSettings
            s = LLMBehaviourSettings(_env_file=None)  # type: ignore[call-arg]
            assert s.max_tokens == 2048

    def test_temperature_override(self) -> None:
        with patch.dict("os.environ", {"LLM_TEMPERATURE": "0.2"}):
            from paios.config.settings import LLMBehaviourSettings
            s = LLMBehaviourSettings(_env_file=None)  # type: ignore[call-arg]
            assert s.temperature == pytest.approx(0.2)


class TestLoggingSettings:
    """Test logging level validation."""

    def test_valid_log_levels(self) -> None:
        for level in ("DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"):
            with patch.dict("os.environ", {"LOG_LEVEL": level}):
                from paios.config.settings import LoggingSettings
                s = LoggingSettings(_env_file=None)  # type: ignore[call-arg]
                assert s.level == level

    def test_invalid_log_level_raises(self) -> None:
        from pydantic import ValidationError
        with patch.dict("os.environ", {"LOG_LEVEL": "VERBOSE"}):
            from paios.config.settings import LoggingSettings
            with pytest.raises(ValidationError):
                LoggingSettings(_env_file=None)  # type: ignore[call-arg]
