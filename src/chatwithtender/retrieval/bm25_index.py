"""BM25 keyword index with safe JSON persistence (no pickle)."""

import json
import re
from pathlib import Path

from rank_bm25 import BM25Okapi

from chatwithtender.models import Chunk

_TOKEN_RE = re.compile(r"[a-z0-9]+")


def tokenize(text: str) -> list[str]:
    """Lowercase alphanumeric tokenizer for BM25."""
    return _TOKEN_RE.findall(text.lower())


class BM25Index:
    """In-memory and JSON-persisted BM25 index over document chunks."""

    def __init__(self, chunks: list[Chunk]) -> None:
        self.chunks = chunks
        self._chunk_map = {c.chunk_id: c for c in chunks}
        corpus = [tokenize(c.embedded_text) for c in chunks]
        self._bm25 = BM25Okapi(corpus) if corpus else None

    def search(self, query: str, top_k: int = 20) -> list[tuple[Chunk, float]]:
        """Return top_k (Chunk, bm25_score) pairs sorted descending."""
        if not self._bm25 or not self.chunks:
            return []
        tokens = tokenize(query)
        if not tokens:
            return []
        scores = self._bm25.get_scores(tokens)
        ranked_indices = sorted(range(len(scores)), key=lambda i: float(scores[i]), reverse=True)[
            :top_k
        ]
        return [
            (self.chunks[idx], float(scores[idx]))
            for idx in ranked_indices
            if float(scores[idx]) > 0.0
        ]

    def save(self, path: Path) -> None:
        """Persist chunks to JSON so BM25 can be rebuilt safely without pickle."""
        path.parent.mkdir(parents=True, exist_ok=True)
        payload = [c.model_dump() for c in self.chunks]
        path.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")

    @classmethod
    def load(cls, path: Path) -> "BM25Index":
        """Load chunks from JSON and rebuild the BM25 index."""
        raw = json.loads(path.read_text(encoding="utf-8"))
        chunks = [Chunk.model_validate(item) for item in raw]
        return cls(chunks)
