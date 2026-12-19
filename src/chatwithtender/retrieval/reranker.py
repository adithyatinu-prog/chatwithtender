"""Optional cross-encoder reranker."""

from chatwithtender.logging_setup import setup_logging
from chatwithtender.models import RetrievedChunk

logger = setup_logging()


class CrossEncoderReranker:
    """Reranks retrieved chunks using a sentence-transformers CrossEncoder."""

    def __init__(self, model_name: str = "cross-encoder/ms-marco-MiniLM-L-6-v2") -> None:
        self.model_name = model_name
        self._model: object | None = None

    def _get_model(self) -> object:
        if self._model is None:
            from sentence_transformers import CrossEncoder

            logger.info("Loading reranker model: %s", self.model_name)
            self._model = CrossEncoder(self.model_name)
        return self._model

    def rerank(
        self, query: str, candidates: list[RetrievedChunk], top_k: int = 6
    ) -> list[RetrievedChunk]:
        """Rerank candidates against query and return top_k."""
        if not candidates:
            return []
        try:
            model = self._get_model()
        except ImportError:
            logger.warning("sentence-transformers not installed; skipping rerank.")
            return candidates[:top_k]

        pairs = [(query, c.chunk.embedded_text) for c in candidates]
        scores = model.predict(pairs)  # type: ignore[attr-defined]
        reranked = [
            RetrievedChunk(chunk=cand.chunk, score=float(score))
            for cand, score in zip(candidates, scores, strict=True)
        ]
        reranked.sort(key=lambda item: item.score, reverse=True)
        return reranked[:top_k]
