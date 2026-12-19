# Release Notes — v0.1.0

Initial public release of **ChatWithTender**.

## Highlights
- **Section-aware PDF Ingestion:** PyMuPDF + pdfplumber table extraction, header/footer cleaning, and optional Tesseract OCR.
- **Hybrid Retrieval:** Local `BAAI/bge-small-en-v1.5` embeddings (ChromaDB) + `rank_bm25` merged with Reciprocal Rank Fusion (`k=60`) and optional Cross-Encoder reranking.
- **Grounded QA & Citation Validation:** Supports Ollama (local/free), Anthropic Claude, and OpenAI; enforces page-level citations and strict abstention.
- **Multi-pass Extraction, Checklist & Risks:** Structured `TenderSummary`, 5-category `BidChecklist`, and severity-tagged `RiskReport`.
- **FastAPI + Streamlit UI + Docker:** Full REST API (`/docs`), interactive UI with PDF page preview, and one-command `docker compose up`.
- **60-Question Evaluation Harness:** Reproducible benchmark across 5 sample Indian government tenders (`make eval`).
