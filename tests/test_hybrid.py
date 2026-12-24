"""Tests for BM25, vector store, RRF fusion, and hash-cached indexing."""

from pathlib import Path

import pytest

from chatwithtender.config import Settings
from chatwithtender.models import Chunk
from chatwithtender.retrieval.bm25_index import BM25Index
from chatwithtender.retrieval.embeddings import HashEmbedder
from chatwithtender.retrieval.hybrid import DocumentIndexManager, reciprocal_rank_fusion
from chatwithtender.retrieval.vector_store import EmbeddingMismatchError, VectorStore


def _sample_chunks() -> list[Chunk]:
    return [
        Chunk(
            doc_id="d1",
            chunk_id="c1",
            text="Earnest Money Deposit (EMD) is INR 4,80,000 payable via NEFT.",
            embedded_text=(
                "EMD > 1.2: Earnest Money Deposit (EMD) is INR 4,80,000 payable via NEFT."
            ),
            page_start=2,
            page_end=2,
            section_title="EMD",
            clause_no="1.2",
        ),
        Chunk(
            doc_id="d1",
            chunk_id="c2",
            text="Liquidated damages at 0.5% per week up to 10% maximum.",
            embedded_text="Penalty > 5.2: Liquidated damages at 0.5% per week up to 10% maximum.",
            page_start=6,
            page_end=6,
            section_title="Penalty",
            clause_no="5.2",
        ),
        Chunk(
            doc_id="d1",
            chunk_id="c3",
            text="Minimum average annual turnover of INR 1.2 Crore in last 3 years.",
            embedded_text="Eligibility > 2.1: Minimum average annual turnover of INR 1.2 Crore.",
            page_start=3,
            page_end=3,
            section_title="Eligibility",
            clause_no="2.1",
        ),
    ]


def test_bm25_search_and_json_persistence(tmp_path: Path) -> None:
    chunks = _sample_chunks()
    idx = BM25Index(chunks)
    hits = idx.search("Earnest Money Deposit EMD", top_k=2)
    assert hits
    assert hits[0][0].chunk_id == "c1"

    save_path = tmp_path / "bm25.json"
    idx.save(save_path)
    loaded = BM25Index.load(save_path)
    hits2 = loaded.search("liquidated damages penalty", top_k=2)
    assert hits2[0][0].chunk_id == "c2"


def test_reciprocal_rank_fusion_merges_and_ranks() -> None:
    chunks = _sample_chunks()
    vec_hits = [(chunks[0], 0.9), (chunks[2], 0.6)]
    bm25_hits = [(chunks[1], 3.2), (chunks[0], 2.5)]
    fused = reciprocal_rank_fusion(vec_hits, bm25_hits, k=60)
    assert fused[0].chunk.chunk_id == "c1"
    assert len(fused) == 3


def test_document_index_manager_caches_by_hash_and_retrieves(tmp_path: Path) -> None:
    sample_pdf = Path("data/sample_tenders/gem_laptops_2026.pdf")
    cfg = Settings(storage_dir=tmp_path / "storage")
    manager = DocumentIndexManager(settings=cfg, embedder=HashEmbedder())

    meta1 = manager.index_pdf(sample_pdf)
    meta2 = manager.index_pdf(sample_pdf)
    assert meta1.doc_id == meta2.doc_id
    assert meta1.pages == 6

    retriever = manager.get_retriever(meta1.doc_id)
    results = retriever.retrieve("What is the EMD amount?", top_k_final=3)
    assert len(results) >= 1
    assert any(r.chunk.page_start == 2 for r in results)

    assert manager.delete_document(meta1.doc_id) is True
    assert manager.get_metadata(meta1.doc_id) is None


def test_vector_store_detects_embedding_dimension_mismatch(tmp_path: Path) -> None:
    chunks = _sample_chunks()
    persist_dir = tmp_path / "vec_mismatch"

    vs_128 = VectorStore(persist_dir=persist_dir, doc_id="d1", embedder=HashEmbedder(dim=128))
    vs_128.add_chunks(chunks)

    vs_64 = VectorStore(persist_dir=persist_dir, doc_id="d1", embedder=HashEmbedder(dim=64))
    with pytest.raises(EmbeddingMismatchError, match="different embedding model"):
        vs_64.search("What is the EMD?", top_k=3)


def test_document_index_manager_reindex_resolves_mismatch(tmp_path: Path) -> None:
    sample_pdf = Path("data/sample_tenders/gem_laptops_2026.pdf")
    cfg = Settings(storage_dir=tmp_path / "storage")

    mgr_128 = DocumentIndexManager(settings=cfg, embedder=HashEmbedder(dim=128))
    meta = mgr_128.index_pdf(sample_pdf)

    mgr_64 = DocumentIndexManager(settings=cfg, embedder=HashEmbedder(dim=64))
    with pytest.raises(EmbeddingMismatchError):
        mgr_64.get_retriever(meta.doc_id).retrieve("What is the EMD?", top_k_final=3)

    mgr_64.reindex_document(meta.doc_id)
    hits = mgr_64.get_retriever(meta.doc_id).retrieve("What is the EMD?", top_k_final=3)
    assert len(hits) >= 1
