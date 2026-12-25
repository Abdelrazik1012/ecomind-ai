"""Central configuration for EcoMind AI.

Every runtime setting is read from environment variables (optionally supplied by
a local ``.env`` file) so that no credential or machine-specific path is ever
hard-coded in the source tree. The module exposes a single immutable
:class:`Settings` object that the rest of the application receives by
dependency injection, which also makes the code easy to test.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

from dotenv import load_dotenv

# Project layout -------------------------------------------------------------
# ``config.py`` lives in ``<project>/app/``, so the project root is its parent.
PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_KNOWLEDGE_DIR = PROJECT_ROOT / "data" / "knowledge_base"
DEFAULT_DATABASE_PATH = PROJECT_ROOT / "data" / "ecomind.db"

# Values used when the matching environment variable is missing or malformed.
DEFAULT_BASE_URL = "https://api.openai.com/v1"
DEFAULT_MODEL = "gpt-4o-mini"


def _env_str(name: str, default: str) -> str:
    value = os.getenv(name)
    return value.strip() if value and value.strip() else default


def _env_float(name: str, default: float) -> float:
    raw = os.getenv(name)
    if not raw:
        return default
    try:
        return float(raw)
    except ValueError:
        return default


def _env_int(name: str, default: int) -> int:
    raw = os.getenv(name)
    if not raw:
        return default
    try:
        return int(raw)
    except ValueError:
        return default


@dataclass(frozen=True)
class Settings:
    """Immutable application settings.

    Attributes are grouped by concern: LLM credentials, retrieval parameters and
    storage locations. ``Settings.from_env()`` is the only place that touches
    ``os.environ``.
    """

    # --- LLM ---------------------------------------------------------------
    openai_api_key: str | None = None
    openai_base_url: str = DEFAULT_BASE_URL
    openai_model: str = DEFAULT_MODEL
    llm_timeout_seconds: float = 30.0
    llm_temperature: float = 0.2
    llm_max_tokens: int = 700

    # --- Retrieval ---------------------------------------------------------
    knowledge_dir: Path = DEFAULT_KNOWLEDGE_DIR
    top_k: int = 4
    chunk_size_words: int = 180
    chunk_overlap_words: int = 40

    # --- Persistence -------------------------------------------------------
    database_path: Path = DEFAULT_DATABASE_PATH

    def __post_init__(self) -> None:
        # Guard against a configuration that would make the chunker loop forever.
        if self.chunk_size_words < 20:
            raise ValueError("chunk_size_words must be at least 20")
        if not 0 <= self.chunk_overlap_words < self.chunk_size_words:
            raise ValueError(
                "chunk_overlap_words must be >= 0 and smaller than chunk_size_words"
            )
        if self.top_k < 1:
            raise ValueError("top_k must be at least 1")
        if self.llm_timeout_seconds <= 0:
            raise ValueError("llm_timeout_seconds must be positive")

    # --- Derived state -----------------------------------------------------
    @property
    def llm_enabled(self) -> bool:
        """True when an API key is configured, i.e. real generation is possible."""
        return bool(self.openai_api_key and self.openai_api_key.strip())

    @property
    def mode(self) -> str:
        """``"llm"`` when credentials exist, otherwise ``"demo"``."""
        return "llm" if self.llm_enabled else "demo"

    @classmethod
    def from_env(cls, env_file: str | Path | None = None) -> "Settings":
        """Build settings from the process environment.

        ``load_dotenv`` does not override variables that are already set, so a
        value exported in the shell (or by a test) always wins over ``.env``.
        """
        candidate = Path(env_file) if env_file else PROJECT_ROOT / ".env"
        if candidate.exists():
            load_dotenv(candidate, override=False)

        api_key = os.getenv("OPENAI_API_KEY")
        base_url = _env_str("OPENAI_BASE_URL", DEFAULT_BASE_URL).rstrip("/")
        model = _env_str("OPENAI_MODEL", DEFAULT_MODEL)

        knowledge_dir = Path(
            _env_str("ECOMIND_KNOWLEDGE_DIR", str(DEFAULT_KNOWLEDGE_DIR))
        ).expanduser()
        database_path = Path(
            _env_str("ECOMIND_DB_PATH", str(DEFAULT_DATABASE_PATH))
        ).expanduser()

        return cls(
            openai_api_key=api_key.strip() if api_key else None,
            openai_base_url=base_url,
            openai_model=model,
            llm_timeout_seconds=_env_float("OPENAI_TIMEOUT_SECONDS", 30.0),
            llm_temperature=_env_float("OPENAI_TEMPERATURE", 0.2),
            llm_max_tokens=_env_int("OPENAI_MAX_TOKENS", 700),
            knowledge_dir=knowledge_dir,
            top_k=_env_int("ECOMIND_TOP_K", 4),
            chunk_size_words=_env_int("ECOMIND_CHUNK_SIZE", 180),
            chunk_overlap_words=_env_int("ECOMIND_CHUNK_OVERLAP", 40),
            database_path=database_path,
        )
