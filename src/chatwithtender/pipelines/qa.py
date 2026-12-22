"""Question-answering pipeline with query rewrite, hybrid retrieval, and citation validation."""

import re
import sys
import time
from pathlib import Path
from typing import Literal

from chatwithtender.config import Settings, get_settings
from chatwithtender.llm.base import LLMClient, get_llm_client
from chatwithtender.llm.prompts import QA_SYSTEM_PROMPT, QUERY_REWRITE_PROMPT
from chatwithtender.models import AnswerResponse, Citation, HistoryTurn, RetrievedChunk
from chatwithtender.retrieval.hybrid import DocumentIndexManager, HybridRetriever

NOT_FOUND_MESSAGE = "Not found in this document."

_STOPWORDS = {
    "what",
    "which",
    "when",
    "where",
    "who",
    "whom",
    "whose",
    "how",
    "the",
    "and",
    "for",
    "from",
    "with",
    "this",
    "that",
    "these",
    "those",
    "are",
    "was",
    "were",
    "any",
    "there",
    "does",
    "did",
    "can",
    "could",
    "per",
    "required",
    "requirement",
    "available",
    "used",
    "need",
}
MIN_TERM_OVERLAP_COUNT = 2
MIN_TERM_OVERLAP_RATIO = 0.40


def _meaningful_terms(text: str) -> list[str]:
    tokens = re.findall(r"[a-z0-9]+", text.lower())
    return [t for t in tokens if len(t) >= 3 and t not in _STOPWORDS]


def _passes_abstention_gate(query: str, retrieved: list[RetrievedChunk]) -> bool:
    """Return True if at least one retrieved chunk has sufficient query-term overlap."""
    q_terms = _meaningful_terms(query)
    if not q_terms:
        return bool(retrieved)

    best_hits = 0
    for item in retrieved:
        chunk_tokens = set(re.findall(r"[a-z0-9]+", item.chunk.embedded_text.lower()))
        hits = sum(
            1
            for qt in q_terms
            if qt in chunk_tokens or (len(qt) >= 4 and qt.rstrip("s") in chunk_tokens)
        )
        if hits > best_hits:
            best_hits = hits

    min_hits = 1 if len(q_terms) <= 2 else MIN_TERM_OVERLAP_COUNT
    return best_hits >= min_hits and (best_hits / len(q_terms)) >= MIN_TERM_OVERLAP_RATIO


def format_context(
    retrieved: list[RetrievedChunk],
    max_chars: int = 12000,
) -> tuple[str, set[int]]:
    """Build deduplicated context string wrapped in <tender_context> and valid page set."""
    seen_ids: set[str] = set()
    lines: list[str] = []
    valid_pages: set[int] = set()
    total_chars = 0

    for item in retrieved:
        ch = item.chunk
        if ch.chunk_id in seen_ids:
            continue
        seen_ids.add(ch.chunk_id)

        clause_label = f"Clause {ch.clause_no}" if ch.clause_no else "Clause -"
        header = f"[Page {ch.page_start} | {clause_label} | {ch.section_title}]"
        clean_body = ch.text.replace("\n", " ").strip()
        entry = f"{header} {clean_body}"

        if total_chars + len(entry) > max_chars and lines:
            break
        lines.append(entry)
        total_chars += len(entry) + 1
        for p in range(ch.page_start, ch.page_end + 1):
            valid_pages.add(p)

    wrapped = "<tender_context>\n" + "\n".join(lines) + "\n</tender_context>"
    return wrapped, valid_pages


def rewrite_query(
    question: str,
    history: list[HistoryTurn],
    llm: LLMClient,
) -> str:
    """Rewrite follow-up question into a standalone query when history exists."""
    if not history:
        return question
    recent = history[-6:]
    hist_text = "\n".join(f"{t.role.upper()}: {t.content}" for t in recent)
    prompt = f"History:\n{hist_text}\n\nQuestion: {question}"
    rewritten = llm.generate(
        system_prompt=QUERY_REWRITE_PROMPT,
        user_prompt=prompt,
        max_tokens=128,
        temperature=0.0,
    ).strip()
    return rewritten or question


def ask_question(
    question: str,
    retriever: HybridRetriever,
    llm: LLMClient,
    history: list[HistoryTurn] | None = None,
    settings: Settings | None = None,
    enable_rerank: bool | None = None,
    retrieval_mode: str = "hybrid",
    abstention_gate: Literal["lexical", "off"] | None = None,
) -> AnswerResponse:
    """Run end-to-end grounded QA with citation validation and abstention."""
    start = time.perf_counter()
    cfg = settings or get_settings()
    hist = history or []

    search_query = rewrite_query(question, hist, llm) if hist else question
    use_rerank = cfg.enable_rerank if enable_rerank is None else enable_rerank
    gate = abstention_gate or cfg.effective_abstention_gate

    retrieved = retriever.retrieve(
        query=search_query,
        top_k_retrieve=cfg.top_k_retrieve,
        top_k_final=cfg.top_k_final,
        enable_rerank=use_rerank,
        mode=retrieval_mode,
    )

    gate_blocked = gate == "lexical" and not _passes_abstention_gate(search_query, retrieved)
    if not retrieved or gate_blocked:
        latency_ms = (time.perf_counter() - start) * 1000.0
        return AnswerResponse(
            answer=NOT_FOUND_MESSAGE,
            citations=[],
            confidence="low",
            found=False,
            sources=retrieved,
            latency_ms=round(latency_ms, 2),
            rewritten_question=search_query if hist else None,
        )

    context_str, valid_pages = format_context(retrieved)
    user_prompt = f"{context_str}\n\nQuestion: {question}"

    raw_json = llm.generate_json(
        system_prompt=QA_SYSTEM_PROMPT,
        user_prompt=user_prompt,
        max_tokens=700,
    )

    found = bool(raw_json.get("found", False))
    answer_text = str(raw_json.get("answer", "")).strip()
    confidence_raw = str(raw_json.get("confidence", "low")).lower()
    confidence = confidence_raw if confidence_raw in {"high", "medium", "low"} else "low"

    valid_citations: list[Citation] = []
    for item in raw_json.get("citations", []) or []:
        if not isinstance(item, dict):
            continue
        page_val = item.get("page")
        quote_val = str(item.get("quote", "")).strip()
        if isinstance(page_val, int) and page_val in valid_pages and quote_val:
            valid_citations.append(Citation(page=page_val, quote=quote_val[:280]))

    if not found or not valid_citations:
        answer_text = NOT_FOUND_MESSAGE
        valid_citations = []
        found = False
        confidence = "low"

    latency_ms = (time.perf_counter() - start) * 1000.0
    return AnswerResponse(
        answer=answer_text,
        citations=valid_citations,
        confidence=confidence,  # type: ignore[arg-type]
        found=found,
        sources=retrieved,
        latency_ms=round(latency_ms, 2),
        rewritten_question=search_query if hist else None,
    )


def main() -> int:
    """CLI entrypoint: python -m chatwithtender.pipelines.qa <pdf> <question>."""
    if len(sys.argv) < 3:
        print(
            "Usage: python -m chatwithtender.pipelines.qa <path/to/tender.pdf> <question>",
            file=sys.stderr,
        )
        return 1

    pdf_path = Path(sys.argv[1])
    question = " ".join(sys.argv[2:])
    cfg = get_settings()
    manager = DocumentIndexManager(settings=cfg)
    meta = manager.index_pdf(pdf_path)
    retriever = manager.get_retriever(meta.doc_id)
    llm = get_llm_client(cfg)
    resp = ask_question(question=question, retriever=retriever, llm=llm, settings=cfg)

    print(f"Answer (found={resp.found}, confidence={resp.confidence}, {resp.latency_ms}ms):")
    print(resp.answer)
    if resp.citations:
        print("\nCitations:")
        for cit in resp.citations:
            print(f"  - p.{cit.page}: {cit.quote}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
