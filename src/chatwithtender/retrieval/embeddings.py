"""Embedding provider wrapping sentence-transformers with a deterministic test fallback."""

import hashlib
import math
from typing import Protocol

from chatwithtender.logging_setup import setup_logging

logger = setup_logging()


class Embedder(Protocol):
    """Protocol for text embedding providers."""

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        """Embed a batch of document texts."""
        ...

    def embed_query(self, text: str) -> list[float]:
        """Embed a single query string."""
        ...


class SentenceTransformerEmbedder:
    """Local CPU/GPU embedder backed by sentence-transformers."""

    def __init__(self, model_name: str = "BAAI/bge-small-en-v1.5") -> None:
        self.model_name = model_name
        self._model: object | None = None

    def _get_model(self) -> object:
        if self._model is None:
            from sentence_transformers import SentenceTransformer

            logger.info("Loading embedding model: %s", self.model_name)
            self._model = SentenceTransformer(self.model_name)
        return self._model

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        """Embed document texts with normalized vectors."""
        if not texts:
            return []
        model = self._get_model()
        vectors = model.encode(texts, normalize_embeddings=True)  # type: ignore[attr-defined]
        return [list(map(float, row)) for row in vectors]

    def embed_query(self, text: str) -> list[float]:
        """Embed a query string with normalized vector."""
        model = self._get_model()
        vector = model.encode([text], normalize_embeddings=True)[0]  # type: ignore[attr-defined]
        return list(map(float, vector))


class HashEmbedder:
    """Lightweight deterministic bag-of-words hash embedder for fast offline tests."""

    def __init__(self, dim: int = 128) -> None:
        self.dim = dim

    def _encode_one(self, text: str) -> list[float]:
        vec = [0.0] * self.dim
        tokens = text.lower().split()
        for tok in tokens:
            digest = hashlib.sha256(tok.encode("utf-8")).digest()
            idx = int.from_bytes(digest[:4], "big") % self.dim
            sign = 1.0 if digest[4] % 2 == 0 else -1.0
            vec[idx] += sign
        norm = math.sqrt(sum(v * v for v in vec)) or 1.0
        return [v / norm for v in vec]

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        """Embed a batch of texts deterministically."""
        return [self._encode_one(t) for t in texts]

    def embed_query(self, text: str) -> list[float]:
        """Embed a single query deterministically."""
        return self._encode_one(text)


def get_embedder(model_name: str = "BAAI/bge-small-en-v1.5") -> Embedder:
    """Return SentenceTransformerEmbedder if available, otherwise HashEmbedder."""
    try:
        import sentence_transformers  # noqa: F401

        return SentenceTransformerEmbedder(model_name=model_name)
    except ImportError:
        logger.warning("sentence-transformers not installed; falling back to HashEmbedder.")
        return HashEmbedder()
