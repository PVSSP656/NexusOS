# tests/conftest.py — shared pytest fixtures for all tests.

import pytest
from pathlib import Path


@pytest.fixture
def project_root() -> Path:
    """Return the absolute path to the project root."""
    return Path(__file__).resolve().parents[1]


@pytest.fixture
def env_file(tmp_path: Path) -> Path:
    """
    Write a minimal .env file in a temp directory for settings tests.
    Avoids reading the real .env during testing.
    """
    env = tmp_path / ".env"
    env.write_text(
        "LM_STUDIO_BASE_URL=http://localhost:1234/v1\n"
        "LM_STUDIO_MODEL=test-model\n"
        "LM_STUDIO_API_KEY=test-key\n"
        "LOG_LEVEL=DEBUG\n"
        "LOG_CONSOLE=false\n"
        "USER_NAME=TestUser\n"
        "DEBUG=false\n",
        encoding="utf-8",
    )
    return env
