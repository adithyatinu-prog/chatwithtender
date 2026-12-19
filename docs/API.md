# API Reference

Interactive OpenAPI documentation is available at `/docs` when running the FastAPI server (`make run`).

## Authentication & Rate Limiting
- In `ENV=production`, `API_KEY` is required and must be passed in the `X-API-Key` header.
- All document endpoints enforce per-IP rate limiting (`RATE_LIMIT_PER_MINUTE`, default `30`).

## Endpoints

| Method | Path | Description |
| :--- | :--- | :--- |
| `GET` | `/health` | Liveness check (`{"status": "ok", "version": "0.1.0"}`) |
| `POST` | `/documents` | Upload a tender PDF (`multipart/form-data`, max 50 MB, max 300 pages) |
| `GET` | `/documents` | List all indexed tender documents |
| `GET` | `/documents/{doc_id}` | Retrieve metadata for a document |
| `DELETE` | `/documents/{doc_id}` | Delete PDF, vector store, BM25 index, and cached outputs |
| `POST` | `/documents/{doc_id}/ask` | Ask a question (`{question, history?, enable_rerank?}`) |
| `GET` | `/documents/{doc_id}/summary` | Get structured `TenderSummary` with page citations |
| `GET` | `/documents/{doc_id}/checklist` | Get grouped `BidChecklist` |
| `GET` | `/documents/{doc_id}/risks` | Get `RiskReport` with severity-tagged clauses |
| `GET` | `/documents/{doc_id}/export?format=md\|json` | Download full analysis report |
