"""CLI entrypoint: python -m chatwithtender.retrieval <pdf> <query>."""

import sys
from pathlib import Path

from chatwithtender.retrieval.hybrid import DocumentIndexManager


def main() -> int:
    """Index a PDF and print top retrieved chunks for a query."""
    if len(sys.argv) < 3:
        print(
            "Usage: python -m chatwithtender.retrieval <path/to/tender.pdf> <query>",
            file=sys.stderr,
        )
        return 1

    pdf_path = Path(sys.argv[1])
    query = " ".join(sys.argv[2:])
    manager = DocumentIndexManager()
    meta = manager.index_pdf(pdf_path)
    retriever = manager.get_retriever(meta.doc_id)
    results = retriever.retrieve(query, top_k_final=5)

    print(f"Doc: {meta.filename} (id={meta.doc_id}, pages={meta.pages}, chunks={meta.chunk_count})")
    print(f"Query: {query}\n")
    for idx, hit in enumerate(results, start=1):
        ch = hit.chunk
        print(
            f"{idx}. [score={hit.score:.4f}] pp.{ch.page_start}-{ch.page_end} "
            f"| {ch.section_title} ({ch.clause_no or '-'})"
        )
        print(f"   {ch.text[:160].replace(chr(10), ' ')}...")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
