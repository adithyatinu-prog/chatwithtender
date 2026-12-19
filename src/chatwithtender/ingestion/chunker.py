"""Section-aware chunker with sentence boundary preservation and table isolation."""

import re
from pathlib import Path

from chatwithtender.config import Settings
from chatwithtender.ingestion.cleaner import clean_pages
from chatwithtender.ingestion.pdf_loader import load_pdf
from chatwithtender.ingestion.sectioner import SectionBlock, split_into_sections
from chatwithtender.models import Chunk, PageContent

_SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?])\s+(?=[A-Z0-9(\[])")


def estimate_tokens(text: str) -> int:
    """Estimate token count (~1.3 tokens per whitespace-delimited word)."""
    words = len(text.split())
    return max(1, int(words * 1.3)) if words else 0


def _split_sentences(text: str) -> list[str]:
    """Split text into sentences without breaking numbered clause prefixes."""
    parts: list[str] = []
    for para in text.split("\n"):
        para_s = para.strip()
        if not para_s:
            continue
        parts.extend(_SENTENCE_SPLIT_RE.split(para_s))
    return [p for p in parts if p.strip()]


def _format_breadcrumb(section_title: str, clause_no: str | None) -> str:
    if clause_no:
        return f"{section_title} > {clause_no}: "
    return f"{section_title}: "


def _split_block_by_tokens(
    block: SectionBlock,
    target_tokens: int,
    max_tokens: int,
    overlap_ratio: float,
) -> list[str]:
    """Split a large SectionBlock into sentence-aligned chunks with overlap."""
    if block.is_table or estimate_tokens(block.text) <= max_tokens:
        return [block.text]

    sentences = _split_sentences(block.text)
    if not sentences:
        return [block.text]

    chunks_text: list[str] = []
    current: list[str] = []
    current_tokens = 0
    overlap_target = int(target_tokens * overlap_ratio)

    for sent in sentences:
        sent_tokens = estimate_tokens(sent)
        if current and current_tokens + sent_tokens > max_tokens:
            chunks_text.append(" ".join(current))
            # Build 15% overlap from tail sentences
            overlap_sents: list[str] = []
            overlap_toks = 0
            for prev_sent in reversed(current):
                prev_toks = estimate_tokens(prev_sent)
                if overlap_toks + prev_toks > overlap_target and overlap_sents:
                    break
                overlap_sents.insert(0, prev_sent)
                overlap_toks += prev_toks
            current = overlap_sents
            current_tokens = overlap_toks

        current.append(sent)
        current_tokens += sent_tokens

    if current:
        chunks_text.append(" ".join(current))

    return chunks_text


def chunk_pages(
    pages: list[PageContent],
    doc_id: str,
    source_file: str = "",
    target_tokens: int = 350,
    max_tokens: int = 450,
    overlap_ratio: float = 0.15,
) -> list[Chunk]:
    """Convert cleaned pages into section-aware Chunk objects."""
    blocks = split_into_sections(pages)
    chunks: list[Chunk] = []
    counter = 0

    for block in blocks:
        sub_texts = _split_block_by_tokens(
            block=block,
            target_tokens=target_tokens,
            max_tokens=max_tokens,
            overlap_ratio=overlap_ratio,
        )
        breadcrumb = _format_breadcrumb(block.section_title, block.clause_no)
        for text in sub_texts:
            counter += 1
            chunk_id = f"{doc_id}_c{counter:04d}"
            chunks.append(
                Chunk(
                    doc_id=doc_id,
                    chunk_id=chunk_id,
                    text=text,
                    embedded_text=f"{breadcrumb}{text}",
                    page_start=block.page_start,
                    page_end=block.page_end,
                    section_title=block.section_title,
                    clause_no=block.clause_no,
                    is_table=block.is_table,
                    source_file=source_file,
                )
            )
    return chunks


def ingest_pdf(
    pdf_path: Path,
    doc_id: str,
    settings: Settings | None = None,
    target_tokens: int = 350,
    max_tokens: int = 450,
) -> tuple[list[PageContent], list[Chunk]]:
    """Full ingestion pipeline: load PDF, clean pages, and produce chunks."""
    raw_pages = load_pdf(pdf_path, settings=settings)
    cleaned = clean_pages(raw_pages)
    chunks = chunk_pages(
        cleaned,
        doc_id=doc_id,
        source_file=pdf_path.name,
        target_tokens=target_tokens,
        max_tokens=max_tokens,
    )
    return cleaned, chunks
