"""Hybrid retrieval combining vector search and BM25 with Reciprocal Rank Fusion."""

import json
import shutil
import uuid
from pathlib import Path

from chatwithtender.config import Settings, get_settings
from chatwithtender.ingestion.chunker import ingest_pdf
from chatwithtender.ingestion.pdf_loader import compute_file_hash
from chatwithtender.models import Chunk, DocumentMetadata, RetrievedChunk
from chatwithtender.retrieval.bm25_index import BM25Index
from chatwithtender.retrieval.embeddings import Embedder, get_embedder
from chatwithtender.retrieval.reranker import CrossEncoderReranker
from chatwithtender.retrieval.vector_store import VectorStore


def reciprocal_rank_fusion(
    vector_hits: list[tuple[Chunk, float]],
    bm25_hits: list[tuple[Chunk, float]],
    k: int = 60,
) -> list[RetrievedChunk]:
    """Merge ranked lists from vector search and BM25 using RRF (k=60)."""
    scores: dict[str, float] = {}
    chunk_by_id: dict[str, Chunk] = {}

    for rank, (chunk, _) in enumerate(vector_hits, start=1):
        chunk_by_id[chunk.chunk_id] = chunk
        scores[chunk.chunk_id] = scores.get(chunk.chunk_id, 0.0) + 1.0 / (k + rank)

    for rank, (chunk, _) in enumerate(bm25_hits, start=1):
        chunk_by_id[chunk.chunk_id] = chunk
        scores[chunk.chunk_id] = scores.get(chunk.chunk_id, 0.0) + 1.0 / (k + rank)

    sorted_ids = sorted(scores, key=lambda cid: scores[cid], reverse=True)
    return [RetrievedChunk(chunk=chunk_by_id[cid], score=scores[cid]) for cid in sorted_ids]


class HybridRetriever:
    """Per-document hybrid retriever with optional cross-encoder reranking."""

    def __init__(
        self,
        vector_store: VectorStore,
        bm25_index: BM25Index,
        reranker: CrossEncoderReranker | None = None,
    ) -> None:
        self.vector_store = vector_store
        self.bm25_index = bm25_index
        self.reranker = reranker

    def retrieve(
        self,
        query: str,
        top_k_retrieve: int = 20,
        top_k_final: int = 6,
        enable_rerank: bool = False,
        mode: str = "hybrid",
    ) -> list[RetrievedChunk]:
        """Retrieve relevant chunks using vector, bm25, or hybrid (RRF) mode."""
        if mode == "vector":
            hits = self.vector_store.search(query, top_k=top_k_retrieve)
            merged = [RetrievedChunk(chunk=c, score=s) for c, s in hits]
        elif mode == "bm25":
            hits = self.bm25_index.search(query, top_k=top_k_retrieve)
            merged = [RetrievedChunk(chunk=c, score=s) for c, s in hits]
        else:
            vec_hits = self.vector_store.search(query, top_k=top_k_retrieve)
            bm25_hits = self.bm25_index.search(query, top_k=top_k_retrieve)
            merged = reciprocal_rank_fusion(vec_hits, bm25_hits, k=60)

        if enable_rerank and self.reranker is not None and merged:
            return self.reranker.rerank(query, merged[:top_k_retrieve], top_k=top_k_final)

        return merged[:top_k_final]


class DocumentIndexManager:
    """Manages document storage, hash-based deduplication, and retriever loading."""

    def __init__(
        self,
        settings: Settings | None = None,
        embedder: Embedder | None = None,
    ) -> None:
        self.settings = settings or get_settings()
        self.storage_dir = self.settings.storage_dir.resolve()
        self.storage_dir.mkdir(parents=True, exist_ok=True)
        self.embedder = embedder or get_embedder(self.settings.embedding_model)
        self._reranker: CrossEncoderReranker | None = None

    def _doc_dir(self, doc_id: str) -> Path:
        candidate = (self.storage_dir / doc_id).resolve()
        if self.storage_dir not in candidate.parents:
            raise ValueError("Invalid document path.")
        return candidate

    def _find_by_hash(self, file_hash: str) -> DocumentMetadata | None:
        for meta in self.list_documents():
            if meta.file_hash == file_hash and meta.status == "ready":
                return meta
        return None

    def index_pdf(self, pdf_path: Path, original_filename: str | None = None) -> DocumentMetadata:
        """Ingest and index a PDF, reusing existing index if SHA-256 hash matches."""
        file_hash = compute_file_hash(pdf_path)
        existing = self._find_by_hash(file_hash)
        if existing is not None:
            return existing

        doc_id = uuid.uuid4().hex[:12]
        doc_dir = self._doc_dir(doc_id)
        doc_dir.mkdir(parents=True, exist_ok=True)

        stored_pdf = doc_dir / "source.pdf"
        shutil.copy2(pdf_path, stored_pdf)

        try:
            pages, chunks = ingest_pdf(stored_pdf, doc_id=doc_id, settings=self.settings)
            vs = VectorStore(doc_dir / "chroma", doc_id=doc_id, embedder=self.embedder)
            vs.add_chunks(chunks)

            bm25 = BM25Index(chunks)
            bm25.save(doc_dir / "bm25.json")

            meta = DocumentMetadata(
                doc_id=doc_id,
                filename=original_filename or pdf_path.name,
                file_hash=file_hash,
                pages=len(pages),
                chunk_count=len(chunks),
                status="ready",
            )
            (doc_dir / "metadata.json").write_text(meta.model_dump_json(indent=2), encoding="utf-8")
            return meta
        except Exception:
            shutil.rmtree(doc_dir, ignore_errors=True)
            raise

    def get_metadata(self, doc_id: str) -> DocumentMetadata | None:
        """Load metadata for a doc_id, or None if not found."""
        meta_path = self._doc_dir(doc_id) / "metadata.json"
        if not meta_path.exists():
            return None
        return DocumentMetadata.model_validate_json(meta_path.read_text(encoding="utf-8"))

    def list_documents(self) -> list[DocumentMetadata]:
        """List all indexed documents sorted newest first."""
        docs: list[DocumentMetadata] = []
        if not self.storage_dir.exists():
            return docs
        for child in self.storage_dir.iterdir():
            if child.is_dir():
                meta_path = child / "metadata.json"
                if meta_path.exists():
                    docs.append(
                        DocumentMetadata.model_validate_json(meta_path.read_text(encoding="utf-8"))
                    )
        docs.sort(key=lambda d: d.created_at, reverse=True)
        return docs

    def get_pdf_path(self, doc_id: str) -> Path | None:
        """Return path to stored source.pdf for a document."""
        pdf_path = self._doc_dir(doc_id) / "source.pdf"
        return pdf_path if pdf_path.exists() else None

    def get_all_chunks(self, doc_id: str) -> list[Chunk]:
        """Load all chunks for a document from bm25.json."""
        bm25_path = self._doc_dir(doc_id) / "bm25.json"
        if not bm25_path.exists():
            return []
        raw = json.loads(bm25_path.read_text(encoding="utf-8"))
        return [Chunk.model_validate(item) for item in raw]

    def get_retriever(self, doc_id: str) -> HybridRetriever:
        """Load VectorStore and BM25Index for a document."""
        doc_dir = self._doc_dir(doc_id)
        if not (doc_dir / "metadata.json").exists():
            raise FileNotFoundError(f"Document {doc_id} not found.")
        vs = VectorStore(doc_dir / "chroma", doc_id=doc_id, embedder=self.embedder)
        bm25 = BM25Index.load(doc_dir / "bm25.json")
        if self._reranker is None and self.settings.enable_rerank:
            self._reranker = CrossEncoderReranker(self.settings.reranker_model)
        return HybridRetriever(vector_store=vs, bm25_index=bm25, reranker=self._reranker)

    def delete_document(self, doc_id: str) -> bool:
        """Delete a document's PDF, vector store, BM25 index, and cached outputs."""
        doc_dir = self._doc_dir(doc_id)
        if not doc_dir.exists():
            return False
        shutil.rmtree(doc_dir, ignore_errors=True)
        return True

    def reindex_document(self, doc_id: str) -> DocumentMetadata:
        """Rebuild vector store and BM25 index for an existing document using current embedder."""
        doc_dir = self._doc_dir(doc_id)
        meta = self.get_metadata(doc_id)
        pdf_path = self.get_pdf_path(doc_id)
        if meta is None or pdf_path is None:
            raise FileNotFoundError(f"Document {doc_id} not found.")

        shutil.rmtree(doc_dir / "chroma", ignore_errors=True)
        pages, chunks = ingest_pdf(pdf_path, doc_id=doc_id, settings=self.settings)
        vs = VectorStore(doc_dir / "chroma", doc_id=doc_id, embedder=self.embedder)
        vs.add_chunks(chunks)

        bm25 = BM25Index(chunks)
        bm25.save(doc_dir / "bm25.json")

        updated = DocumentMetadata(
            doc_id=doc_id,
            filename=meta.filename,
            file_hash=meta.file_hash,
            pages=len(pages),
            chunk_count=len(chunks),
            status="ready",
        )
        (doc_dir / "metadata.json").write_text(updated.model_dump_json(indent=2), encoding="utf-8")
        return updated
