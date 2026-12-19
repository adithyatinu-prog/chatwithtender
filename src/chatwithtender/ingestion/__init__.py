"""PDF ingestion pipeline: loading, OCR, cleaning, sectioning, and chunking."""

from chatwithtender.ingestion.chunker import chunk_pages, ingest_pdf
from chatwithtender.ingestion.cleaner import clean_pages, clean_text
from chatwithtender.ingestion.pdf_loader import (
    PDFIngestionError,
    compute_file_hash,
    load_pdf,
    validate_pdf_bytes,
)
from chatwithtender.ingestion.sectioner import SectionBlock, detect_heading, split_into_sections

__all__ = [
    "PDFIngestionError",
    "SectionBlock",
    "chunk_pages",
    "clean_pages",
    "clean_text",
    "compute_file_hash",
    "detect_heading",
    "ingest_pdf",
    "load_pdf",
    "split_into_sections",
    "validate_pdf_bytes",
]
