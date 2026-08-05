"""Shared test fixtures.

Every fixture here keeps tests hermetic: an isolated data directory, no
network, and the null LLM provider. Tests that genuinely need a model server
must opt in with the ``requires_llm`` marker, so the default suite runs
offline and in seconds.
"""

from __future__ import annotations

from collections.abc import Iterator
from pathlib import Path

import pytest

from lisan.config.settings import Device, Settings

_FIXTURES = Path(__file__).resolve().parent / "fixtures"

#: The brief's first worked example (also in tests/fixtures/ and examples/text/).
AYAH = (_FIXTURES / "ayah.txt").read_text(encoding="utf-8").strip()

#: The brief's second worked example.
SENTENCE = (_FIXTURES / "student_sentence.txt").read_text(encoding="utf-8").strip()


@pytest.fixture
def settings(tmp_path: Path) -> Settings:
    """Isolated, offline settings.

    ``llm.provider = "null"`` means the pipeline exercises every stage without
    calling a model, so these tests assert on the *deterministic* half of the
    output -- which is exactly the half that must never regress.
    """
    config = Settings()
    config.storage.data_dir = tmp_path / "data"
    config.storage.database_url = f"sqlite:///{tmp_path / 'test.db'}"
    config.llm.provider = "null"
    config.device = Device.CPU
    config.ensure_dirs()
    return config


@pytest.fixture
def store(settings: Settings):
    from lisan.store.jobs import JobStore

    return JobStore(settings)


@pytest.fixture
def client(settings: Settings) -> Iterator:
    """A TestClient over an app wired to the isolated settings."""
    from fastapi.testclient import TestClient

    from lisan.api.app import create_app

    with TestClient(create_app(settings)) as test_client:
        yield test_client


@pytest.fixture
def document(settings: Settings):
    """A small analysed document, built without any LLM."""
    from lisan.pipeline.pipeline import Pipeline

    return Pipeline(settings=settings).run_from_transcript(
        AYAH, language="ar", title="Test"
    )
