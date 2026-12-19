"""Section and clause heading detection for Indian government tenders."""

import re
from dataclasses import dataclass

from chatwithtender.models import PageContent

_SECTION_KEYWORDS = (
    "eligibility criteria",
    "emd",
    "earnest money deposit",
    "bid validity",
    "scope of work",
    "payment terms",
    "penalty",
    "liquidated damages",
    "termination",
    "evaluation criteria",
    "technical specifications",
    "documents required",
    "performance security",
    "general terms and conditions",
    "special terms and conditions",
    "notice inviting tender",
    "schedule of requirements",
)

_SECTION_HEADER_RE = re.compile(
    r"^(?P<label>(?:SECTION|PART|ANNEXURE|APPENDIX|SCHEDULE)\s+[A-Z0-9IVX]+)"
    r"(?:\s*[:\-–]\s*(?P<title>.+))?$",
    re.IGNORECASE,
)

_CLAUSE_RE = re.compile(
    r"^(?P<clause>(?:Clause\s+)?\d+(?:\.\d+){0,3})\.?\s+(?P<title>[A-Z][^\n]{2,90})$"
)


@dataclass(frozen=True)
class SectionBlock:
    """A logical section or clause span with page bounds."""

    section_title: str
    clause_no: str | None
    text: str
    page_start: int
    page_end: int
    is_table: bool = False


def detect_heading(line: str) -> tuple[str | None, str | None]:
    """Return (section_title, clause_no) if line looks like a heading/clause, else (None, None)."""
    stripped = line.strip()
    if not stripped or len(stripped) > 120:
        return None, None

    sec_match = _SECTION_HEADER_RE.match(stripped)
    if sec_match:
        label = sec_match.group("label").strip()
        title = (sec_match.group("title") or "").strip()
        full = f"{label}: {title}" if title else label
        return full, None

    clause_match = _CLAUSE_RE.match(stripped)
    if clause_match:
        clause_no = clause_match.group("clause").strip()
        title = clause_match.group("title").strip().rstrip(":")
        # Avoid matching plain sentences that start with a number (e.g. "2025 is the year...")
        if len(title.split()) <= 12 and not title.endswith("."):
            return title, clause_no

    lowered = stripped.rstrip(":").lower()
    if any(kw == lowered or lowered.startswith(kw + ":") for kw in _SECTION_KEYWORDS):
        return stripped.rstrip(":"), None

    if stripped.isupper() and 2 <= len(stripped.split()) <= 8:
        return stripped.title(), None

    return None, None


def split_into_sections(pages: list[PageContent]) -> list[SectionBlock]:
    """Split cleaned pages into section/clause blocks plus standalone table blocks."""
    blocks: list[SectionBlock] = []
    current_title = "General"
    current_clause: str | None = None
    current_lines: list[str] = []
    current_page_start = pages[0].page_number if pages else 1
    current_page_end = current_page_start

    def flush_current() -> None:
        text = "\n".join(current_lines).strip()
        if text:
            blocks.append(
                SectionBlock(
                    section_title=current_title,
                    clause_no=current_clause,
                    text=text,
                    page_start=current_page_start,
                    page_end=current_page_end,
                    is_table=False,
                )
            )

    for page in pages:
        for line in page.text.splitlines():
            sec_title, clause_no = detect_heading(line)
            if sec_title is not None:
                flush_current()
                current_lines = [line.strip()]
                if clause_no is None:
                    current_title = sec_title
                    current_clause = None
                else:
                    current_title = sec_title
                    current_clause = clause_no
                current_page_start = page.page_number
                current_page_end = page.page_number
            else:
                if not current_lines:
                    current_page_start = page.page_number
                current_lines.append(line)
                current_page_end = page.page_number

        for table_md in page.tables:
            blocks.append(
                SectionBlock(
                    section_title=current_title,
                    clause_no=current_clause,
                    text=table_md,
                    page_start=page.page_number,
                    page_end=page.page_number,
                    is_table=True,
                )
            )

    flush_current()
    return blocks
