"""Tests for PDF text cleaner."""

from chatwithtender.ingestion.cleaner import clean_pages, clean_text
from chatwithtender.models import PageContent


def test_clean_text_fixes_hyphenation_bullets_and_whitespace() -> None:
    raw = "The pro-\ncurement of lap-\ntops.\n• Item one\n● Item two   here\n\n\n\nEnd"
    cleaned = clean_text(raw)
    assert "procurement" in cleaned
    assert "laptops" in cleaned
    assert "- Item one" in cleaned
    assert "- Item two here" in cleaned
    assert "\n\n\n" not in cleaned


def test_clean_pages_removes_repeated_headers_footers_and_page_numbers() -> None:
    pages = [
        PageContent(
            page_number=1,
            text="GOVT TENDER 2026\nClause 1.1 Scope\nPage 1 of 3\nFooter Corp",
        ),
        PageContent(
            page_number=2,
            text="GOVT TENDER 2026\nClause 1.2 EMD\nPage 2 of 3\nFooter Corp",
        ),
        PageContent(
            page_number=3,
            text="GOVT TENDER 2026\nClause 1.3 Penalty\n- 3 -\nFooter Corp",
        ),
    ]
    cleaned = clean_pages(pages)
    for page in cleaned:
        assert "GOVT TENDER 2026" not in page.text
        assert "Footer Corp" not in page.text
        assert "Page " not in page.text
        assert "- 3 -" not in page.text
    assert "Clause 1.2 EMD" in cleaned[1].text
