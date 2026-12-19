"""Tests for sectioner and section-aware chunker."""

from pathlib import Path

import pymupdf

from chatwithtender.ingestion.chunker import chunk_pages, ingest_pdf
from chatwithtender.models import PageContent


def test_chunker_preserves_page_and_clause_numbers_on_synthetic_pdf(tmp_path: Path) -> None:
    pdf_path = tmp_path / "synthetic_tender.pdf"
    doc = pymupdf.open()

    p1 = doc.new_page()
    p1.insert_text(
        (50, 72),
        "SECTION I: NOTICE INVITING TENDER\n"
        "1.1 Earnest Money Deposit\n"
        "The bidder must deposit INR 2,00,000 as EMD before the deadline.",
        fontsize=11,
    )

    p2 = doc.new_page()
    p2.insert_text(
        (50, 72),
        "SECTION II: ELIGIBILITY CRITERIA\n"
        "2.1 Annual Turnover\n"
        "The bidder must have an average annual turnover of INR 1 Crore.",
        fontsize=11,
    )

    doc.save(str(pdf_path))
    doc.close()

    pages, chunks = ingest_pdf(pdf_path, doc_id="syn-1")
    assert len(pages) == 2
    assert any(c.clause_no == "1.1" and c.page_start == 1 for c in chunks)
    assert any(c.clause_no == "2.1" and c.page_start == 2 for c in chunks)
    emd_chunk = next(c for c in chunks if c.clause_no == "1.1")
    assert "Earnest Money Deposit > 1.1:" in emd_chunk.embedded_text


def test_chunker_isolates_tables_and_splits_long_sections() -> None:
    long_sentences = " ".join(
        [f"Sentence number {i} specifies compliance requirements for bidders." for i in range(120)]
    )
    pages = [
        PageContent(
            page_number=1,
            text=f"SECTION III: TECHNICAL SPECS\n{long_sentences}",
            tables=["| Item | Qty |\n| --- | --- |\n| Laptop | 400 |"],
        )
    ]
    chunks = chunk_pages(pages, doc_id="doc-tbl", target_tokens=100, max_tokens=140)
    table_chunks = [c for c in chunks if c.is_table]
    text_chunks = [c for c in chunks if not c.is_table]

    assert len(table_chunks) == 1
    assert "| Laptop | 400 |" in table_chunks[0].text
    assert len(text_chunks) >= 3
