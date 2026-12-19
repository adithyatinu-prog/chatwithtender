# Architecture & Design Decisions

## ADR-001: Tech Stack & Local-First Defaults
- **Decision:** Python 3.11+, FastAPI, Streamlit, PyMuPDF + pdfplumber, `BAAI/bge-small-en-v1.5` via `sentence-transformers`, ChromaDB, `rank_bm25`, and a provider-agnostic LLM layer (Anthropic, OpenAI, Ollama, Mock).
- **Rationale:** Local embeddings and ChromaDB allow zero-cost evaluation and offline/Ollama operation, while FastAPI + Pydantic v2 keeps the API production-ready and strictly typed.

## ADR-002: Storage & Document Identification
- **Decision:** Store uploaded PDFs under `<STORAGE_DIR>/<doc_id>/source.pdf` using a generated UUID (`doc_id`) and deduplicate/cache by SHA-256 file hash.
- **Rationale:** Prevents path traversal from user-supplied filenames and avoids re-embedding identical documents.

## ADR-003: Groundedness & Abstention
- **Decision:** Every QA answer must cite retrieved page numbers. Citation validation drops any cited page not present in the retrieved context; if no valid citations remain or `found=false`, return `"Not found in this document."`
- **Rationale:** Prevents hallucinated numbers, dates, or clauses in high-stakes tender bidding.

## ADR-004: Graceful Fallbacks for Local Vector & Embedding Dependencies
- **Decision:** `VectorStore` uses ChromaDB (`chromadb.PersistentClient`) when installed and falls back to a persistent JSON + NumPy cosine store (`vectors.json`); `get_embedder` uses `sentence-transformers` when installed and falls back to a deterministic `HashEmbedder`.
- **Rationale:** Keeps full ChromaDB + `BAAI/bge-small-en-v1.5` in `pyproject.toml`, Docker, and CI while allowing fast offline/low-disk unit testing and development without multi-hundred-MB downloads.
