"""Vector store wrapper: ChromaDB when available, with persistent NumPy cosine fallback."""

import json
from pathlib import Path
from typing import Any

import numpy as np

from chatwithtender.logging_setup import setup_logging
from chatwithtender.models import Chunk
from chatwithtender.retrieval.embeddings import Embedder

logger = setup_logging()

EMBEDDING_MISMATCH_MESSAGE = (
    "This document was indexed with a different embedding model. Please re-index it."
)


class EmbeddingMismatchError(RuntimeError):
    """Raised when the active embedder dimension does not match the stored index."""


class VectorStore:
    """Persistent per-document vector store (ChromaDB or JSON+NumPy fallback)."""

    def __init__(self, persist_dir: Path, doc_id: str, embedder: Embedder) -> None:
        self.persist_dir = persist_dir
        self.doc_id = doc_id
        self.embedder = embedder
        self.persist_dir.mkdir(parents=True, exist_ok=True)
        self._collection: Any | None = None
        self._fallback_path = self.persist_dir / "vectors.json"
        self._records: list[dict[str, Any]] = []
        self._meta: dict[str, Any] = {}

        try:
            import chromadb

            client = chromadb.PersistentClient(path=str(self.persist_dir))
            self._collection = client.get_or_create_collection(
                name=f"doc_{doc_id}".replace("-", "_"),
                metadata={"hnsw:space": "cosine"},
            )
        except ImportError:
            logger.warning("chromadb not installed; using persistent JSON+NumPy vector store.")
            if self._fallback_path.exists():
                raw = json.loads(self._fallback_path.read_text(encoding="utf-8"))
                if isinstance(raw, dict):
                    self._meta = dict(raw.get("metadata") or {})
                    self._records = list(raw.get("records") or [])
                elif isinstance(raw, list):
                    # Backwards compatibility with legacy list-only vectors.json
                    self._records = raw
                    if self._records and "embedding" in self._records[0]:
                        self._meta = {"embedding_dim": len(self._records[0]["embedding"])}

    def add_chunks(self, chunks: list[Chunk]) -> None:
        """Embed and upsert document chunks along with embedder metadata."""
        if not chunks:
            return
        texts = [c.embedded_text for c in chunks]
        embeddings = self.embedder.embed_documents(texts)
        embed_dim = len(embeddings[0]) if embeddings else 0
        embedder_class = type(self.embedder).__name__
        ids = [c.chunk_id for c in chunks]
        metadatas: list[dict[str, Any]] = [
            {
                "doc_id": c.doc_id,
                "chunk_id": c.chunk_id,
                "page_start": c.page_start,
                "page_end": c.page_end,
                "section_title": c.section_title,
                "clause_no": c.clause_no or "",
                "is_table": c.is_table,
                "source_file": c.source_file,
                "raw_text": c.text,
            }
            for c in chunks
        ]

        if self._collection is not None:
            self._collection.modify(
                metadata={
                    "hnsw:space": "cosine",
                    "embedder_class": embedder_class,
                    "embedding_dim": embed_dim,
                }
            )
            self._collection.upsert(
                ids=ids,
                documents=texts,
                embeddings=embeddings,
                metadatas=metadatas,
            )
            return

        by_id = {rec["id"]: rec for rec in self._records}
        for cid, doc_text, emb, meta in zip(ids, texts, embeddings, metadatas, strict=True):
            by_id[cid] = {
                "id": cid,
                "document": doc_text,
                "embedding": emb,
                "metadata": meta,
            }
        self._records = list(by_id.values())
        self._meta = {"embedder_class": embedder_class, "embedding_dim": embed_dim}
        payload = {"metadata": self._meta, "records": self._records}
        self._fallback_path.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")

    def _check_dimension(self, stored_dim: int | None, query_dim: int) -> None:
        if stored_dim is not None and stored_dim > 0 and stored_dim != query_dim:
            raise EmbeddingMismatchError(EMBEDDING_MISMATCH_MESSAGE)

    def _chunk_from_record(self, cid: str, doc_text: str, meta: dict[str, Any]) -> Chunk:
        return Chunk(
            doc_id=str(meta.get("doc_id", self.doc_id)),
            chunk_id=str(cid),
            text=str(meta.get("raw_text", doc_text)),
            embedded_text=str(doc_text),
            page_start=int(meta.get("page_start", 1)),
            page_end=int(meta.get("page_end", 1)),
            section_title=str(meta.get("section_title", "General")),
            clause_no=str(meta["clause_no"]) if meta.get("clause_no") else None,
            is_table=bool(meta.get("is_table", False)),
            source_file=str(meta.get("source_file", "")),
        )

    def search(self, query: str, top_k: int = 20) -> list[tuple[Chunk, float]]:
        """Query the vector store and return top_k (Chunk, similarity_score) pairs."""
        query_vec = self.embedder.embed_query(query)
        query_dim = len(query_vec)

        if self._collection is not None:
            count = self._collection.count()
            if count == 0:
                return []
            col_meta = self._collection.metadata or {}
            stored_dim = col_meta.get("embedding_dim")
            self._check_dimension(int(stored_dim) if stored_dim is not None else None, query_dim)

            n_results = min(top_k, count)
            try:
                result = self._collection.query(
                    query_embeddings=[query_vec],
                    n_results=n_results,
                    include=["documents", "metadatas", "distances"],
                )
            except Exception as exc:
                if "dimension" in str(exc).lower():
                    raise EmbeddingMismatchError(EMBEDDING_MISMATCH_MESSAGE) from exc
                raise
            ids = (result.get("ids") or [[]])[0]
            docs = (result.get("documents") or [[]])[0]
            metas = (result.get("metadatas") or [[]])[0]
            dists = (result.get("distances") or [[]])[0]
            return [
                (self._chunk_from_record(cid, doc_text, meta), max(0.0, 1.0 - float(dist)))
                for cid, doc_text, meta, dist in zip(ids, docs, metas, dists, strict=True)
            ]

        if not self._records:
            return []
        stored_dim = self._meta.get("embedding_dim")
        if stored_dim is None and "embedding" in self._records[0]:
            stored_dim = len(self._records[0]["embedding"])
        self._check_dimension(int(stored_dim) if stored_dim is not None else None, query_dim)

        q_arr = np.array(query_vec, dtype=np.float32)
        q_norm = float(np.linalg.norm(q_arr)) or 1.0
        scored: list[tuple[dict[str, Any], float]] = []
        for rec in self._records:
            v_arr = np.array(rec["embedding"], dtype=np.float32)
            v_norm = float(np.linalg.norm(v_arr)) or 1.0
            sim = float(np.dot(q_arr, v_arr) / (q_norm * v_norm))
            scored.append((rec, max(0.0, sim)))
        scored.sort(key=lambda pair: pair[1], reverse=True)
        return [
            (
                self._chunk_from_record(rec["id"], rec["document"], rec["metadata"]),
                sim,
            )
            for rec, sim in scored[:top_k]
        ]
