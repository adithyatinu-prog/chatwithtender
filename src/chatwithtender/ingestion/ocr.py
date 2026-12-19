"""Optional OCR fallback for scanned PDF pages."""

from pathlib import Path

from chatwithtender.logging_setup import setup_logging

logger = setup_logging()


def ocr_page(pdf_path: Path, page_number: int) -> str:
    """Run OCR on a single 1-indexed PDF page using pytesseract and pdf2image.

    Returns extracted text, or empty string if OCR dependencies are unavailable.
    """
    try:
        import pytesseract
        from pdf2image import convert_from_path
    except ImportError:
        logger.warning("OCR requested but pytesseract/pdf2image are not installed.")
        return ""

    try:
        images = convert_from_path(
            str(pdf_path),
            first_page=page_number,
            last_page=page_number,
            dpi=200,
        )
        if not images:
            return ""
        text: str = pytesseract.image_to_string(images[0])
        return text.strip()
    except Exception as exc:  # noqa: BLE001
        logger.warning("OCR failed on page %d: %s", page_number, exc)
        return ""
