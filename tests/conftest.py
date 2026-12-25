"""Shared pytest fixtures.

The fixtures keep the tests hermetic: no test ever touches the project's real
SQLite file, and none of them needs an API key. The knowledge base is loaded once
per session because building the TF-IDF index is the slowest step.
"""

from __future__ import annotations

import dataclasses
import sys
from pathlib import Path

import pytest

# Make ``import app`` work no matter where pytest is invoked from.
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from app.config import Settings  # noqa: E402
from app.database import ReportDatabase  # noqa: E402
from app.rag import KnowledgeBase  # noqa: E402


@pytest.fixture(scope="session")
def project_root() -> Path:
    return PROJECT_ROOT


@pytest.fixture(scope="session")
def knowledge_dir(project_root: Path) -> Path:
    return project_root / "data" / "knowledge_base"


@pytest.fixture(scope="session")
def knowledge_base(knowledge_dir: Path) -> KnowledgeBase:
    return KnowledgeBase.from_directory(knowledge_dir)


@pytest.fixture
def settings(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Settings:
    """Settings that point at a temporary database and guarantee Demo Mode."""
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    base = Settings.from_env(env_file=tmp_path / "absent.env")
    return dataclasses.replace(
        base,
        database_path=tmp_path / "test.db",
        knowledge_dir=PROJECT_ROOT / "data" / "knowledge_base",
    )


@pytest.fixture
def database(tmp_path: Path) -> ReportDatabase:
    db = ReportDatabase(tmp_path / "reports.db")
    db.initialize()
    return db
