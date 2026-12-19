"""PDF loading with PyMuPDF (text) and pdfplumber (tables), with security checks."""

import hashlib
from pathlib import Path

import pdfplumber
import pymupdf

from chatwithtender.config import Settings, get_settings
from chatwithtender.ingestion.ocr import ocr_page
from chatwithtender.models import PageContent

PDF_MAGIC_BYTES = b"%PDF-"


class PDFIngestionError(ValueError):
    """Raised when a PDF fails validation or cannot be safely parsed."""


def compute_file_hash(file_path: Path) -> str:
    """Compute SHA-256 hex digest of a file."""
    hasher = hashlib.sha256()
    with file_path.open("rb") as f:
        for block in iter(lambda: f.read(65536), b""):
            hasher.update(block)
    return hasher.hexdigest()


def validate_pdf_bytes(data: bytes, max_bytes: int) -> None:
    """Verify PDF magic bytes and size limit."""
    if len(data) == 0:
        raise PDFIngestionError("Uploaded file is empty.")
    if len(data) > max_bytes:
        raise PDFIngestionError(f"File exceeds maximum allowed size of {max_bytes} bytes.")
    if not data.startswith(PDF_MAGIC_BYTES):
        raise PDFIngestionError("Invalid file format: missing %PDF- header.")


def _table_to_markdown(rows: list[list[str | None]]) -> str:
    """Convert extracted pdfplumber table rows into a clean markdown table."""
    cleaned_rows = [
        [cell.replace("\n", " ").strip() if cell else "" for cell in row]
        for row in rows
        if any(cell and cell.strip() for cell in row)
    ]
    if not cleaned_rows:
        return ""

    col_count = max(len(r) for r in cleaned_rows)
    padded = [r + [""] * (col_count - len(r)) for r in cleaned_rows]
    header = "| " + " | ".join(padded[0]) + " |"
    sep = "| " + " | ".join(["---"] * col_count) + " |"
    body = ["| " + " | ".join(r) + " |" for r in padded[1:]]
    return "\n".join([header, sep, *body])


def load_pdf(pdf_path: Path, settings: Settings | None = None) -> list[PageContent]:
    """Load text and tables per page from a PDF file.

    Enforces page count limit, encryption rejection, and total character cap.
    """
    cfg = settings or get_settings()
    if not pdf_path.exists() or not pdf_path.is_file():
        raise PDFIngestionError("PDF file not found.")

    raw_head = pdf_path.read_bytes()[:8]
    if not raw_head.startswith(PDF_MAGIC_BYTES):
        raise PDFIngestionError("Invalid PDF file: missing %PDF- magic bytes.")

    if pdf_path.stat().st_size > cfg.max_upload_bytes:
        raise PDFIngestionError(f"PDF exceeds max upload size of {cfg.max_upload_mb} MB.")

    try:
        doc = pymupdf.open(str(pdf_path))
    except Exception as exc:
        raise PDFIngestionError(f"Unable to open PDF: {exc}") from exc

    try:
        if doc.is_encrypted:
            raise PDFIngestionError("Encrypted or password-protected PDFs are not supported.")

        if len(doc) == 0:
            raise PDFIngestionError("PDF has zero pages.")
        if len(doc) > cfg.max_pages:
            raise PDFIngestionError(
                f"PDF has {len(doc)} pages, exceeding the limit of {cfg.max_pages}."
            )

        pages: list[PageContent] = []
        total_chars = 0

        with pdfplumber.open(str(pdf_path)) as plumber_doc:
            for idx in range(len(doc)):
                page_num = idx + 1
                fitz_page = doc[idx]
                text = fitz_page.get_text("text") or ""
                used_ocr = False

                if len(text.strip()) < 50 and cfg.enable_ocr:
                    ocr_text = ocr_page(pdf_path, page_num)
                    if ocr_text:
                        text = ocr_text
                        used_ocr = True

                tables: list[str] = []
                if idx < len(plumber_doc.pages):
                    raw_tables = plumber_doc.pages[idx].extract_tables() or []
                    for tbl in raw_tables:
                        md = _table_to_markdown(tbl)
                        if md:
                            tables.append(md)

                total_chars += len(text) + sum(len(t) for t in tables)
                if total_chars > cfg.max_extracted_chars:
                    raise PDFIngestionError(
                        "Extracted text exceeds maximum character safety limit."
                    )

                pages.append(
                    PageContent(
                        page_number=page_num,
                        text=text,
                        tables=tables,
                        used_ocr=used_ocr,
                    )
                )
        return pages
    finally:
        doc.close()
