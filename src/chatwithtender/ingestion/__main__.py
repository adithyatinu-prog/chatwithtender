"""CLI entrypoint: python -m chatwithtender.ingestion <pdf>."""

import sys
from pathlib import Path

from chatwithtender.ingestion.chunker import ingest_pdf


def main() -> int:
    """Ingest a PDF and print chunks with page numbers and section metadata."""
    if len(sys.argv) < 2:
        print("Usage: python -m chatwithtender.ingestion <path/to/tender.pdf>", file=sys.stderr)
        return 1

    pdf_path = Path(sys.argv[1])
    pages, chunks = ingest_pdf(pdf_path, doc_id="cli-preview")
    print(f"Loaded {len(pages)} pages -> {len(chunks)} chunks\n")
    for ch in chunks:
        clause = f" | {ch.clause_no}" if ch.clause_no else ""
        tbl = " [TABLE]" if ch.is_table else ""
        print(
            f"[{ch.chunk_id}] pp.{ch.page_start}-{ch.page_end} | "
            f"{ch.section_title}{clause}{tbl} ({len(ch.text)} chars)"
        )
        preview = ch.text.replace("\n", " ")[:140]
        print(f"  {preview}...")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
