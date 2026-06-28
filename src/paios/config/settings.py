"""
config/settings.py — PAIOS centralised configuration.

All configuration is loaded from the .env file at project root.
Never import raw os.environ anywhere else in the codebase.
Change LM_STUDIO_MODEL in .env to switch models with zero code changes.
"""

from pathlib import Path
from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


# ── Project root is two levels above this file ──────────────────────────────
# src/paios/config/settings.py → ../../.. = project root
_PROJECT_ROOT = Path(__file__).resolve().parents[3]


class LLMSettings(BaseSettings):
    """Settings for the local LLM provider (LM Studio)."""

    model_config = SettingsConfigDict(
        env_file=_PROJECT_ROOT / ".env",
        env_prefix="LM_STUDIO_",
        extra="ignore",
    )

    base_url: str = Field(
        default="http://localhost:1234/v1",
        description="LM Studio OpenAI-compatible API base URL.",
    )
    model: str = Field(
        default="qwen2.5-0.5b-instruct",
        description="Model identifier as shown in LM Studio.",
    )
    api_key: str = Field(
        default="lm-studio",
        description="Placeholder key — LM Studio does not validate this.",
    )


class LLMBehaviourSettings(BaseSettings):
    """Controls how the LLM generates responses."""

    model_config = SettingsConfigDict(
        env_file=_PROJECT_ROOT / ".env",
        env_prefix="LLM_",
        extra="ignore",
    )

    max_tokens: int = Field(default=2048, ge=64, le=32768)
    temperature: float = Field(default=0.7, ge=0.0, le=2.0)
    context_window_turns: int = Field(default=20, ge=1, le=200)
    timeout_seconds: int = Field(default=60, ge=5, le=300)


class PathSettings(BaseSettings):
    """Filesystem paths used by PAIOS."""

    model_config = SettingsConfigDict(
        env_file=_PROJECT_ROOT / ".env",
        extra="ignore",
    )

    database_path: Path = Field(default=_PROJECT_ROOT / "data" / "paios.db")
    log_dir: Path = Field(default=_PROJECT_ROOT / "logs")

    def ensure_dirs(self) -> None:
        """Create data and log directories if they don't exist."""
        self.database_path.parent.mkdir(parents=True, exist_ok=True)
        self.log_dir.mkdir(parents=True, exist_ok=True)


class LoggingSettings(BaseSettings):
    """Controls structured logging behaviour."""

    model_config = SettingsConfigDict(
        env_file=_PROJECT_ROOT / ".env",
        env_prefix="LOG_",
        extra="ignore",
    )

    level: str = Field(default="INFO", pattern="^(DEBUG|INFO|WARNING|ERROR|CRITICAL)$")
    console: bool = Field(default=True)


class AppSettings(BaseSettings):
    """General application settings."""

    model_config = SettingsConfigDict(
        env_file=_PROJECT_ROOT / ".env",
        extra="ignore",
    )

    user_name: str = Field(default="Subbu")
    debug: bool = Field(default=False)


class Settings:
    """
    Aggregate settings object — the single import point for all config.

    Usage:
        from paios.config.settings import get_settings
        cfg = get_settings()
        print(cfg.llm.base_url)
    """

    def __init__(self) -> None:
        self.llm = LLMSettings()
        self.llm_behaviour = LLMBehaviourSettings()
        self.paths = PathSettings()
        self.logging = LoggingSettings()
        self.app = AppSettings()

        # Ensure required directories exist on first load
        self.paths.ensure_dirs()

    def __repr__(self) -> str:
        return (
            f"Settings("
            f"model={self.llm.model!r}, "
            f"base_url={self.llm.base_url!r}, "
            f"user={self.app.user_name!r}, "
            f"debug={self.app.debug})"
        )


# ── Module-level singleton ───────────────────────────────────────────────────
# Import this everywhere — never instantiate Settings() directly.
_settings_instance: Settings | None = None


def get_settings() -> Settings:
    """Return the cached Settings singleton. Thread-safe for read access."""
    global _settings_instance
    if _settings_instance is None:
        _settings_instance = Settings()
    return _settings_instance
