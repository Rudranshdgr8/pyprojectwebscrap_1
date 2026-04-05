"""
config.py — Central configuration management.

Loads settings from environment variables (with .env file support).
API keys are NEVER hardcoded; they must be set via environment variables.
"""

import os
from dotenv import load_dotenv

# Load .env file if present
load_dotenv()


class Config:
    """Application configuration loaded from environment variables."""

    # ── OpenAI / LLM Settings ──────────────────────────────────────────
    OPENAI_API_KEY: str = os.getenv("OPENAI_API_KEY", "")
    OPENAI_BASE_URL: str = os.getenv("OPENAI_BASE_URL", "").strip() or None  # None → default
    OPENAI_MODEL: str = os.getenv("OPENAI_MODEL", "gpt-3.5-turbo")

    # ── Network / Retry Settings ───────────────────────────────────────
    REQUEST_TIMEOUT: int = int(os.getenv("REQUEST_TIMEOUT", "30"))
    MAX_RETRIES: int = int(os.getenv("MAX_RETRIES", "3"))
    RATE_LIMIT_DELAY: float = float(os.getenv("RATE_LIMIT_DELAY", "1.0"))

    # ── Scraping Settings ──────────────────────────────────────────────
    # Maximum tokens per chunk when splitting long reviews for the LLM
    MAX_TOKENS_PER_CHUNK: int = int(os.getenv("MAX_TOKENS_PER_CHUNK", "2048"))

    # ── Output Settings ────────────────────────────────────────────────
    DEFAULT_OUTPUT_DIR: str = os.path.join(os.path.dirname(__file__), "output")

    @classmethod
    def validate(cls, require_api_key: bool = True) -> list[str]:
        """
        Validate configuration and return a list of error messages.
        Returns an empty list if everything is valid.
        """
        errors = []
        if require_api_key and not cls.OPENAI_API_KEY:
            errors.append(
                "OPENAI_API_KEY is not set. "
                "Set it via environment variable or .env file. "
                "Use --skip-llm to run without LLM analysis."
            )
        if cls.REQUEST_TIMEOUT <= 0:
            errors.append("REQUEST_TIMEOUT must be a positive integer.")
        if cls.MAX_RETRIES < 0:
            errors.append("MAX_RETRIES must be non-negative.")
        return errors

    @classmethod
    def summary(cls) -> str:
        """Return a human-readable summary of current configuration."""
        api_key_display = (
            f"{cls.OPENAI_API_KEY[:8]}...{cls.OPENAI_API_KEY[-4:]}"
            if len(cls.OPENAI_API_KEY) > 12
            else "(not set)"
        )
        return (
            f"  Model:         {cls.OPENAI_MODEL}\n"
            f"  API Key:       {api_key_display}\n"
            f"  Base URL:      {cls.OPENAI_BASE_URL or '(default OpenAI)'}\n"
            f"  Timeout:       {cls.REQUEST_TIMEOUT}s\n"
            f"  Max Retries:   {cls.MAX_RETRIES}\n"
            f"  Rate Limit:    {cls.RATE_LIMIT_DELAY}s between calls\n"
            f"  Max Tokens:    {cls.MAX_TOKENS_PER_CHUNK} per chunk"
        )
