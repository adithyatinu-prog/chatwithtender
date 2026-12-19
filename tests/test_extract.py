"""Tests for structured extraction, checklist generation, and risk detection."""

from pathlib import Path

from chatwithtender.config import Settings
from chatwithtender.llm.mock_client import MockLLMClient
from chatwithtender.pipelines.checklist import generate_checklist
from chatwithtender.pipelines.extract import extract_tender_summary
from chatwithtender.pipelines.risks import detect_risks
from chatwithtender.retrieval.embeddings import HashEmbedder
from chatwithtender.retrieval.hybrid import DocumentIndexManager


def test_extract_summary_checklist_and_risks_on_all_sample_tenders(tmp_path: Path) -> None:
    cfg = Settings(storage_dir=tmp_path / "storage", llm_provider="mock")
    manager = DocumentIndexManager(settings=cfg, embedder=HashEmbedder())
    llm = MockLLMClient()

    sample_pdfs = sorted(Path("data/sample_tenders").glob("*.pdf"))
    assert len(sample_pdfs) >= 5

    for pdf_path in sample_pdfs:
        meta = manager.index_pdf(pdf_path)
        retriever = manager.get_retriever(meta.doc_id)

        summary_cache = tmp_path / "storage" / meta.doc_id / "summary.json"
        summary = extract_tender_summary(
            meta.doc_id, retriever=retriever, llm=llm, cache_path=summary_cache
        )
        assert summary.doc_id == meta.doc_id
        assert summary_cache.exists()
        # Verify cache hit
        cached_summary = extract_tender_summary(
            meta.doc_id, retriever=retriever, llm=llm, cache_path=summary_cache
        )
        assert cached_summary.doc_id == meta.doc_id

        checklist = generate_checklist(meta.doc_id, retriever=retriever, llm=llm)
        assert len(checklist.groups) == 5

        risks = detect_risks(meta.doc_id, retriever=retriever, llm=llm)
        assert risks.doc_id == meta.doc_id
