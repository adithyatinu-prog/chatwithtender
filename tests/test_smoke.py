"""Smoke tests for package imports, configuration, and logging."""

from chatwithtender import __version__
from chatwithtender.config import get_settings
from chatwithtender.logging_setup import setup_logging
from chatwithtender.models import TenderSummary


def test_version_and_settings() -> None:
    assert __version__ == "0.1.0"
    settings = get_settings()
    assert settings.max_upload_mb == 50
    assert settings.top_k_final == 6


def test_logging_and_summary_model() -> None:
    logger = setup_logging()
    assert logger.name == "chatwithtender"
    summary = TenderSummary(doc_id="test-doc")
    assert summary.doc_id == "test-doc"
    assert summary.eligibility == []
