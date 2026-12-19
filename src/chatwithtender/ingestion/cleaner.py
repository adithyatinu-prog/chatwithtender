"""Text cleaning for extracted PDF pages: headers/footers, hyphenation, whitespace."""

import re
from collections import Counter

from chatwithtender.models import PageContent

_PAGE_NUM_PATTERNS = [
    re.compile(r"^\s*page\s+\d+\s*(of\s+\d+)?\s*$", re.IGNORECASE),
    re.compile(r"^\s*-\s*\d+\s*-\s*$"),
    re.compile(r"^\s*\d+\s*/\s*\d+\s*$"),
]
_WATERMARK_RE = re.compile(
    r"^\s*(draft|confidential|sample\s+copy|for\s+reference\s+only)\s*$",
    re.IGNORECASE,
)
_HYPHEN_BREAK_RE = re.compile(r"(\w)-\s*\n\s*(\w)")
_BULLET_RE = re.compile(r"^[•●▪▫◦‣⁃]\s*", re.MULTILINE)
_MULTI_SPACE_RE = re.compile(r"[ \t]{2,}")
_MULTI_NEWLINE_RE = re.compile(r"\n{3,}")


def _detect_repeated_edge_lines(pages: list[PageContent]) -> set[str]:
    """Identify header/footer lines repeated across >= 50% of pages (min 3 pages)."""
    if len(pages) < 3:
        return set()

    edge_counts: Counter[str] = Counter()
    for page in pages:
        lines = [ln.strip() for ln in page.text.splitlines() if ln.strip()]
        if not lines:
            continue
        candidates = set(lines[:2] + lines[-2:])
        for line in candidates:
            if len(line) <= 120:
                edge_counts[line] += 1

    threshold = max(3, len(pages) // 2)
    return {line for line, count in edge_counts.items() if count >= threshold}


def clean_text(text: str, repeated_lines: set[str] | None = None) -> str:
    """Clean a single page's text while preserving paragraph structure."""
    if not text:
        return ""

    repeated = repeated_lines or set()
    cleaned_lines: list[str] = []
    for raw_line in text.splitlines():
        stripped = raw_line.strip()
        if not stripped:
            cleaned_lines.append("")
            continue
        if stripped in repeated:
            continue
        if any(pat.match(stripped) for pat in _PAGE_NUM_PATTERNS):
            continue
        if _WATERMARK_RE.match(stripped):
            continue
        cleaned_lines.append(stripped)

    joined = "\n".join(cleaned_lines)
    joined = _HYPHEN_BREAK_RE.sub(r"\1\2", joined)
    joined = _BULLET_RE.sub("- ", joined)
    joined = _MULTI_SPACE_RE.sub(" ", joined)
    joined = _MULTI_NEWLINE_RE.sub("\n\n", joined)
    return joined.strip()


def clean_pages(pages: list[PageContent]) -> list[PageContent]:
    """Clean all pages in a document, removing repeated headers and footers."""
    repeated = _detect_repeated_edge_lines(pages)
    return [
        PageContent(
            page_number=p.page_number,
            text=clean_text(p.text, repeated),
            tables=p.tables,
            used_ocr=p.used_ocr,
        )
        for p in pages
    ]
