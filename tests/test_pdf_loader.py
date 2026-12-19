"""Tests for PDF loader and security validation."""

from pathlib import Path

import pymupdf
import pytest

from chatwithtender.config import Settings
from chatwithtender.ingestion.pdf_loader import (
    PDFIngestionError,
    compute_file_hash,
    load_pdf,
    validate_pdf_bytes,
)


def _make_pdf(path: Path, pages: list[str], encrypt: bool = False) -> Path:
    doc = pymupdf.open()
    for text in pages:
        p = doc.new_page()
        p.insert_text((50, 72), text, fontsize=11)
    if encrypt:
        doc.save(
            str(path),
            encryption=pymupdf.PDF_ENCRYPT_AES_256,
            owner_pw="owner",
            user_pw="user",
        )
    else:
        doc.save(str(path))
    doc.close()
    return path


def test_validate_pdf_bytes_rejects_non_pdf() -> None:
    with pytest.raises(PDFIngestionError, match="missing %PDF-"):
        validate_pdf_bytes(b"not a pdf", max_bytes=1024)


def test_validate_pdf_bytes_rejects_empty_and_oversized() -> None:
    with pytest.raises(PDFIngestionError, match="empty"):
        validate_pdf_bytes(b"", max_bytes=1024)
    with pytest.raises(PDFIngestionError, match="exceeds"):
        validate_pdf_bytes(b"%PDF-1.4" + b"0" * 2000, max_bytes=100)


def test_load_pdf_extracts_pages_and_hash(tmp_path: Path) -> None:
    pdf_path = _make_pdf(
        tmp_path / "sample.pdf",
        ["SECTION I: NIT\nEMD is INR 50,000.", "SECTION II: Eligibility\n3 years experience."],
    )
    pages = load_pdf(pdf_path)
    assert len(pages) == 2
    assert pages[0].page_number == 1
    assert "50,000" in pages[0].text
    assert pages[1].page_number == 2
    assert len(compute_file_hash(pdf_path)) == 64


def test_load_pdf_rejects_encrypted(tmp_path: Path) -> None:
    pdf_path = _make_pdf(tmp_path / "secret.pdf", ["Hidden"], encrypt=True)
    with pytest.raises(PDFIngestionError, match="Encrypted"):
        load_pdf(pdf_path)


def test_load_pdf_enforces_page_limit(tmp_path: Path) -> None:
    pdf_path = _make_pdf(tmp_path / "many.pdf", ["p1", "p2", "p3"])
    cfg = Settings(max_pages=2)
    with pytest.raises(PDFIngestionError, match="exceeding the limit"):
        load_pdf(pdf_path, settings=cfg)
