"""Streamlit web interface for ChatWithTender."""

import html
import tempfile
from pathlib import Path

import pymupdf
import streamlit as st

from chatwithtender.config import get_settings
from chatwithtender.ingestion.pdf_loader import PDFIngestionError, validate_pdf_bytes
from chatwithtender.llm.base import get_llm_client
from chatwithtender.models import AnswerResponse, HistoryTurn
from chatwithtender.pipelines.checklist import generate_checklist
from chatwithtender.pipelines.extract import extract_tender_summary
from chatwithtender.pipelines.qa import ask_question
from chatwithtender.pipelines.risks import detect_risks
from chatwithtender.retrieval.hybrid import DocumentIndexManager
from chatwithtender.retrieval.vector_store import EmbeddingMismatchError

EXAMPLE_QUESTIONS = [
    "What is the EMD?",
    "What are the eligibility criteria?",
    "What documents do I need?",
    "What is the last date to submit?",
    "Any penalty clauses?",
]


def render_page_preview_png(
    pdf_path: Path, page_number: int, highlight_quote: str | None = None
) -> bytes:
    """Render a 1-indexed PDF page to PNG bytes, highlighting matching quote text."""
    doc = pymupdf.open(str(pdf_path))
    try:
        idx = max(0, min(page_number - 1, len(doc) - 1))
        page = doc[idx]
        if highlight_quote:
            snippet = " ".join(highlight_quote.split()[:8])
            if len(snippet) >= 8:
                for rect in page.search_for(snippet):
                    page.add_highlight_annot(rect)
        pix = page.get_pixmap(dpi=150)
        return bytes(pix.tobytes("png"))
    finally:
        doc.close()


def _handle_embedding_mismatch(
    exc: EmbeddingMismatchError,
    manager: DocumentIndexManager,
    doc_id: str,
    key_prefix: str,
) -> None:
    """Show a friendly warning with a Re-index button on embedding dimension mismatch."""
    st.warning(str(exc))
    if st.button("Re-index", type="primary", key=f"reindex_{key_prefix}_{doc_id}"):
        manager.reindex_document(doc_id)
        st.success("Document re-indexed successfully.")
        st.rerun()


def _safe_text(value: object) -> str:
    """Escape any LLM-derived string before display."""
    return html.escape(str(value)) if value is not None else "Not found"


def main() -> None:
    """Render the Streamlit application."""
    st.set_page_config(
        page_title="ChatWithTender",
        page_icon="📄",
        layout="wide",
    )
    st.title("ChatWithTender")
    st.caption(
        "Grounded RAG for Indian Government Tender PDFs (GeM, CPPP, State Portals). "
        "Not legal advice — always verify against the original document."
    )

    settings = get_settings()
    if "manager" not in st.session_state:
        st.session_state.manager = DocumentIndexManager(settings=settings)
    if "chat_history" not in st.session_state:
        st.session_state.chat_history = {}
    if "preview_page" not in st.session_state:
        st.session_state.preview_page = None
    if "preview_quote" not in st.session_state:
        st.session_state.preview_quote = None

    manager: DocumentIndexManager = st.session_state.manager

    with st.sidebar:
        st.header("Tender Document")
        uploaded = st.file_uploader("Upload Tender PDF", type=["pdf"])
        if uploaded is not None and st.button("Index PDF", type="primary"):
            raw = uploaded.getvalue()
            try:
                validate_pdf_bytes(raw, max_bytes=settings.max_upload_bytes)
                with tempfile.NamedTemporaryFile(suffix=".pdf", delete=False) as tmp:
                    tmp.write(raw)
                    tmp_path = Path(tmp.name)
                try:
                    meta = manager.index_pdf(tmp_path, original_filename=Path(uploaded.name).name)
                    st.session_state.selected_doc_id = meta.doc_id
                    st.success(
                        f"Indexed {meta.filename} ({meta.pages} pages, {meta.chunk_count} chunks)"
                    )
                finally:
                    tmp_path.unlink(missing_ok=True)
            except PDFIngestionError as exc:
                st.error(str(exc))

        docs = manager.list_documents()
        doc_options = {f"{d.filename} ({d.pages}p) [{d.doc_id}]": d.doc_id for d in docs}
        selected_label = st.selectbox(
            "Select Document",
            options=list(doc_options.keys()) if doc_options else ["No documents indexed"],
        )
        selected_doc_id = doc_options.get(selected_label) if doc_options else None

        st.divider()
        st.header("Model Settings")
        provider = st.selectbox(
            "LLM Provider",
            options=["ollama", "anthropic", "openai", "mock"],
            index=["ollama", "anthropic", "openai", "mock"].index(settings.llm_provider),
        )
        model_name = st.text_input("Model", value=settings.llm_model)
        enable_rerank = st.toggle("Enable Cross-Encoder Rerank", value=settings.enable_rerank)

    if not selected_doc_id:
        st.info("Upload a tender PDF from the sidebar to begin.")
        return

    llm = get_llm_client(settings=settings, provider_override=provider, model_override=model_name)
    retriever = manager.get_retriever(selected_doc_id)
    doc_dir = manager.storage_dir / selected_doc_id
    pdf_path = manager.get_pdf_path(selected_doc_id)

    tab_chat, tab_summary, tab_checklist, tab_risks, tab_sources = st.tabs(
        ["Chat", "Summary", "Checklist", "Risks", "Sources"]
    )

    with tab_chat:
        st.subheader("Ask Questions")
        cols = st.columns(len(EXAMPLE_QUESTIONS))
        triggered_q: str | None = None
        for idx, ex_q in enumerate(EXAMPLE_QUESTIONS):
            if cols[idx].button(ex_q, key=f"ex_{idx}"):
                triggered_q = ex_q

        doc_history: list[dict[str, object]] = st.session_state.chat_history.setdefault(
            selected_doc_id, []
        )

        col_main, col_preview = st.columns([3, 2])
        with col_main:
            for msg_idx, entry in enumerate(doc_history):
                role = str(entry["role"])
                with st.chat_message(role):
                    st.write(str(entry["content"]))
                    resp_obj = entry.get("response")
                    if isinstance(resp_obj, AnswerResponse):
                        if resp_obj.citations:
                            cit_cols = st.columns(len(resp_obj.citations))
                            for c_idx, cit in enumerate(resp_obj.citations):
                                if cit_cols[c_idx].button(
                                    f"p.{cit.page}", key=f"cit_{msg_idx}_{c_idx}"
                                ):
                                    st.session_state.preview_page = cit.page
                                    st.session_state.preview_quote = cit.quote
                        if resp_obj.sources:
                            with st.expander("Show source text"):
                                for src in resp_obj.sources:
                                    ch = src.chunk
                                    st.markdown(
                                        f"**p.{ch.page_start} | {ch.section_title}** "
                                        f"(score: {src.score:.4f})"
                                    )
                                    st.text(ch.text)

            user_q = st.chat_input("Ask a question about this tender...") or triggered_q
            if user_q:
                hist_turns = [
                    HistoryTurn(role=str(h["role"]), content=str(h["content"]))  # type: ignore[arg-type]
                    for h in doc_history
                    if h["role"] in {"user", "assistant"}
                ]
                try:
                    answer_resp = ask_question(
                        question=user_q,
                        retriever=retriever,
                        llm=llm,
                        history=hist_turns,
                        settings=settings,
                        enable_rerank=enable_rerank,
                    )
                    doc_history.append({"role": "user", "content": user_q})
                    doc_history.append(
                        {
                            "role": "assistant",
                            "content": answer_resp.answer,
                            "response": answer_resp,
                        }
                    )
                    if answer_resp.citations:
                        st.session_state.preview_page = answer_resp.citations[0].page
                        st.session_state.preview_quote = answer_resp.citations[0].quote
                    st.rerun()
                except EmbeddingMismatchError as exc:
                    _handle_embedding_mismatch(exc, manager, selected_doc_id, "chat")

        with col_preview:
            st.subheader("PDF Page Preview")
            if pdf_path and st.session_state.preview_page:
                png_bytes = render_page_preview_png(
                    pdf_path,
                    st.session_state.preview_page,
                    st.session_state.preview_quote,
                )
                st.image(png_bytes, caption=f"Page {st.session_state.preview_page}")
            else:
                st.caption("Click a citation chip (e.g., p.2) to preview the referenced page.")

    with tab_summary:
        try:
            summary = extract_tender_summary(
                selected_doc_id,
                retriever=retriever,
                llm=llm,
                cache_path=doc_dir / "summary.json",
            )
            c1, c2, c3 = st.columns(3)
            c1.metric("Tender Number", str(summary.tender_number.value or "N/A"))
            c2.metric("Estimated Value", str(summary.estimated_value.value or "N/A"))
            c3.metric("EMD Amount", str(summary.emd_amount.value or "N/A"))

            st.markdown("#### Key Dates")
            st.write(
                {
                    "Published": summary.published_date.value,
                    "Submission Deadline": summary.bid_submission_deadline.value,
                    "Bid Opening": summary.bid_opening_date.value,
                    "Bid Validity": summary.bid_validity_days.value,
                }
            )
            st.markdown("#### Eligibility Criteria")
            for crit in summary.eligibility:
                st.write(
                    f"- **{_safe_text(crit.category)}:** "
                    f"{_safe_text(crit.requirement)} (p.{crit.page or '-'})"
                )

            st.download_button(
                "Export Summary (JSON)",
                data=summary.model_dump_json(indent=2),
                file_name=f"summary_{selected_doc_id}.json",
                mime="application/json",
            )
        except EmbeddingMismatchError as exc:
            _handle_embedding_mismatch(exc, manager, selected_doc_id, "summary")

    with tab_checklist:
        try:
            checklist = generate_checklist(
                selected_doc_id,
                retriever=retriever,
                llm=llm,
                cache_path=doc_dir / "checklist.json",
            )
            for grp in checklist.groups:
                st.markdown(f"#### {grp.category}")
                for it in grp.items:
                    st.checkbox(
                        f"{it.task} (p.{it.page or '-'})", key=f"chk_{grp.category}_{it.task[:20]}"
                    )
        except EmbeddingMismatchError as exc:
            _handle_embedding_mismatch(exc, manager, selected_doc_id, "checklist")

    with tab_risks:
        try:
            risks = detect_risks(
                selected_doc_id,
                retriever=retriever,
                llm=llm,
                cache_path=doc_dir / "risks.json",
            )
            if not risks.flags:
                st.success("No major risk flags detected.")
            for flag in risks.flags:
                st.warning(f"[{flag.severity.upper()}] {flag.reason} (p.{flag.page or '-'})")
        except EmbeddingMismatchError as exc:
            _handle_embedding_mismatch(exc, manager, selected_doc_id, "risks")

    with tab_sources:
        chunks = manager.get_all_chunks(selected_doc_id)
        st.write(f"Total indexed chunks: {len(chunks)}")
        for ch in chunks:
            with st.expander(f"p.{ch.page_start} | {ch.section_title} ({ch.clause_no or '-'})"):
                st.text(ch.text)


if __name__ == "__main__":
    main()
