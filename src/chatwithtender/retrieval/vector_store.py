"""Vector store wrapper: ChromaDB when available, with persistent NumPy cosine fallback."""

import json
from pathlib import Path
from typing import Any

import numpy as np

from chatwithtender.logging_setup import setup_logging
from chatwithtender.models import Chunk
from chatwithtender.retrieval.embeddings import Embedder

logger = setup_logging()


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
                self._records = json.loads(self._fallback_path.read_text(encoding="utf-8"))

    def add_chunks(self, chunks: list[Chunk]) -> None:
        """Embed and upsert document chunks."""
        if not chunks:
            return
        texts = [c.embedded_text for c in chunks]
        embeddings = self.embedder.embed_documents(texts)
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
        self._fallback_path.write_text(
            json.dumps(self._records, ensure_ascii=False), encoding="utf-8"
        )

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

        if self._collection is not None:
            count = self._collection.count()
            if count == 0:
                return []
            n_results = min(top_k, count)
            result = self._collection.query(
                query_embeddings=[query_vec],
                n_results=n_results,
                include=["documents", "metadatas", "distances"],
            )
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
