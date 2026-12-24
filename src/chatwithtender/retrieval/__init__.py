"""Hybrid retrieval layer: embeddings, ChromaDB, BM25, RRF, and reranking."""

from chatwithtender.retrieval.bm25_index import BM25Index
from chatwithtender.retrieval.embeddings import Embedder, HashEmbedder, get_embedder
from chatwithtender.retrieval.hybrid import (
    DocumentIndexManager,
    HybridRetriever,
    reciprocal_rank_fusion,
)
from chatwithtender.retrieval.reranker import CrossEncoderReranker
from chatwithtender.retrieval.vector_store import EmbeddingMismatchError, VectorStore

__all__ = [
    "BM25Index",
    "CrossEncoderReranker",
    "DocumentIndexManager",
    "Embedder",
    "EmbeddingMismatchError",
    "HashEmbedder",
    "HybridRetriever",
    "VectorStore",
    "get_embedder",
    "reciprocal_rank_fusion",
]
