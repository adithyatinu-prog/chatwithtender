# ChatWithTender

**Ask questions about Indian government tender PDFs (GeM, CPPP/eProcure, State Portals) and get grounded answers with page-number citations.**

![CI](https://img.shields.io/badge/CI-GitHub_Actions-2088FF?logo=github-actions&logoColor=white)
![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)
![Python 3.11+](https://img.shields.io/badge/Python-3.11%2B-blue.svg)

---

## Demo

> See [`docs/DEMO_SCRIPT.md`](docs/DEMO_SCRIPT.md) for the 45-second walkthrough script (upload, grounded Q&A with highlighted PDF page preview, abstention, summary, checklist, risks, and export).

---

## The Problem

Indian government tenders are 40 to 200 pages of dense legal and technical text. Small suppliers and MSMEs miss clauses (EMD, eligibility, turnover, experience, document lists, penalties) and lose bids or money. Reading one tender properly takes 1 to 3 hours. ChatWithTender reduces first-pass understanding to under a minute, with every answer traceable to a page.

---

## Key Features

- **Grounded Q&A with Page Citations:** Every claim cites the exact page number (`p.2`) and supporting quote; unanswerable questions return `"Not found in this document."`
- **Section- & Clause-Aware Chunking:** Preserves `SECTION` headers, clause numbers (`1.2`, `2.1`), and isolated markdown tables.
- **Hybrid Retrieval + Optional Reranking:** Combines local embeddings (`BAAI/bge-small-en-v1.5` via ChromaDB) and `rank_bm25` using Reciprocal Rank Fusion (`k=60`), with optional Cross-Encoder reranking.
- **Structured `TenderSummary`:** Multi-pass extraction of dates, EMD, MSME exemptions, turnover, eligibility, documents required, penalties, and evaluation method.
- **Bid Checklist & Risk Flags:** Auto-generates a 5-stage bid preparation checklist and flags high-risk clauses (short bid window, no price variation, unilateral termination, mandatory site visit).
- **Provider-Agnostic LLM Layer:** Works 100% free locally with **Ollama**, or with **Anthropic Claude** and **OpenAI**.

---

## Benchmark Results

Evaluated via `make eval` on `data/eval/gold_qa.jsonl` (**60 questions** across **5 sample Indian government tenders**: 50 answerable + 10 unanswerable, using the offline `MockLLMClient` baseline):

| Configuration | Hit@3 | Hit@6 | Citation Acc | Answer Acc | Abstention Acc | p50 (ms) | p95 (ms) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Vector only (450t) | 88.0% | 94.0% | 92.0% | 82.0% | 90.0% | 1.54 | 2.78 |
| BM25 only (450t) | 96.0% | 100.0% | 98.0% | 82.0% | 50.0% | 0.65 | 1.15 |
| **Hybrid RRF (450t)** | **96.0%** | **100.0%** | **98.0%** | **88.0%** | **50.0%** | **1.29** | **1.78** |
| Hybrid RRF (250t) | 96.0% | 100.0% | 98.0% | 88.0% | 50.0% | 2.26 | 3.74 |

Hybrid RRF (`k=60`) achieves **100% Hit@6** and **98% Citation Accuracy**, outperforming single-signal vector search on exact Indian procurement terms (`EMD`, `Udyam`, `QCBS`, `INR` figures). See [`docs/EVALUATION.md`](docs/EVALUATION.md) for failure analysis.

---

## Architecture

```mermaid
flowchart LR
    PDF["Tender PDF"] --> Load["PyMuPDF + pdfplumber (+ optional OCR)"]
    Load --> Clean["Cleaner (headers, footers, hyphens)"]
    Clean --> Sec["Sectioner & Clause Chunker"]
    Sec --> Vec["Vector Store (ChromaDB / bge-small)"]
    Sec --> BM25["BM25 Index (rank_bm25)"]
    Q["User Question"] --> Rewrite["Query Rewriter"]
    Rewrite --> RRF["Hybrid RRF (k=60) + Optional Reranker"]
    Vec --> RRF
    BM25 --> RRF
    RRF --> LLM["LLM Layer (Ollama / Claude / OpenAI)"]
    LLM --> Val["Citation Validator & Abstention Gate"]
    Val --> Ans["Grounded Answer + Page Citations"]
```

1. **Ingest:** Validate `%PDF-` magic bytes, size/page limits, and extract text + tables (with optional Tesseract OCR).
2. **Clean & Section:** Strip repeated headers/footers/page numbers and detect tender clauses & tables.
3. **Chunk & Index:** Build 250–450 token clause-aligned chunks with breadcrumbs and store in ChromaDB + BM25 under `./storage/<doc_id>/`.
4. **Hybrid Retrieval:** Merge top-20 vector and top-20 BM25 results with RRF (`k=60`), optionally reranked to top-6.
5. **Grounded Generation:** Prompt the LLM with `<tender_context>` delimiters and strict anti-injection rules.
6. **Citation Validation:** Strip any cited page absent from retrieved chunks; abstain with `"Not found in this document."` if ungrounded.

---

## Quickstart

### Local (3 commands)
```bash
pip install -e ".[dev]" && cp .env.example .env
make run   # Starts FastAPI at http://localhost:8000/docs
make ui    # Starts Streamlit UI at http://localhost:8501
```

### Docker (1 command)
```bash
docker compose up --build
```
API runs on `http://localhost:8000` and Streamlit UI on `http://localhost:8501`.

### Free Local Setup with Ollama
```bash
ollama pull llama3.1:8b
# In .env: LLM_PROVIDER=ollama and LLM_MODEL=llama3.1:8b
make ui
```

---

## Example Questions & Output

- *"What is the EMD amount?"* -> `INR 4,80,000 (2% of estimated value) via online e-PBG or NEFT/RTGS.` `[p.2]`
- *"Are MSMEs exempted from paying EMD?"* -> `Yes, MSEs with valid Udyam Registration and DPIIT Startups are exempted.` `[p.2]`
- *"What is the helicopter landing pad requirement?"* -> `Not found in this document.`

---

## Configuration

| Variable | Default | Description |
| :--- | :--- | :--- |
| `ENV` | `development` | `development` or `production` (enforces `API_KEY`) |
| `API_KEY` | `""` | Required in `X-API-Key` header when set / in production |
| `LLM_PROVIDER` | `ollama` | `ollama`, `anthropic`, `openai`, or `mock` |
| `LLM_MODEL` | `llama3.1:8b` | Model name for the chosen provider |
| `EMBEDDING_MODEL` | `BAAI/bge-small-en-v1.5` | Local `sentence-transformers` model |
| `TOP_K_RETRIEVE` | `20` | Candidates fetched per retriever |
| `TOP_K_FINAL` | `6` | Chunks passed to the LLM |
| `ENABLE_RERANK` | `false` | Enable Cross-Encoder reranking |
| `ENABLE_OCR` | `false` | Enable `pytesseract` OCR fallback for scanned pages |
| `MAX_UPLOAD_MB` | `50` | Max PDF upload size in MB |
| `MAX_PAGES` | `300` | Max pages allowed per PDF |
| `STORAGE_DIR` | `./storage` | Local directory for PDFs, indexes, and caches |
| `RATE_LIMIT_PER_MINUTE` | `30` | Per-IP API rate limit |

---

## Project Structure

```
chatwithtender/
├── src/chatwithtender/
│   ├── ingestion/      # pdf_loader, ocr, cleaner, sectioner, chunker
│   ├── retrieval/      # embeddings, vector_store, bm25_index, hybrid, reranker
│   ├── llm/            # base, anthropic, openai, ollama, mock, prompts
│   ├── pipelines/      # qa, extract, checklist, risks
│   ├── api/            # FastAPI routes, deps, security middleware
│   ├── ui/             # Streamlit app with page preview
│   └── evals/          # gold_qa runner, metrics, LLM judge
├── data/
│   ├── sample_tenders/ # 5 public-style tender PDFs + SOURCES.md
│   └── eval/           # gold_qa.jsonl (60 questions)
├── docs/               # ARCHITECTURE, DECISIONS, EVALUATION, THREAT_MODEL
└── tests/              # Unit, integration, and security tests
```

---

## Security

- **Upload Hardening:** Validates `application/pdf` MIME type, `%PDF-` magic bytes, 50 MB size limit, 300-page limit, encrypted PDF rejection, and character-count cap.
- **Path Traversal Prevention:** Files are stored under generated UUIDs (`<STORAGE_DIR>/<doc_id>/source.pdf`); `doc_id` is strictly validated.
- **Prompt Injection Defense:** Document text is wrapped in `<tender_context>` delimiters; system prompts instruct the LLM to ignore in-document instructions; all outputs are Pydantic-validated and HTML-escaped in the UI.
- **API & Supply-Chain Security:** Optional/production `API_KEY` auth, per-IP rate limiting, security headers, no `pickle`/`eval`/`shell=True`, plus CI `bandit`, `pip-audit`, `gitleaks`, and CodeQL. See [`SECURITY.md`](SECURITY.md) and [`docs/THREAT_MODEL.md`](docs/THREAT_MODEL.md).

---

## Evaluation & Honest Limitations

- **Scanned PDFs:** Requires `ENABLE_OCR=true` with Tesseract + Poppler installed; complex multi-column scans may lose table structure.
- **Complex Tables:** Merged-cell BoQ tables can still fragment across rows.
- **Regional Languages:** Currently optimized for English tenders; Hindi/regional scripts require additional OCR language packs.
- **Hallucination Risk:** Citation validation blocks fabricated page numbers, but users must always verify critical dates, EMD, and legal clauses against the original tender PDF.

---

## Roadmap

See [`docs/ROADMAP.md`](docs/ROADMAP.md) for upcoming features (multi-document comparison, Hindi support, portal alerts, bid-draft generation, WhatsApp bot).

---

## Contributing & License

Contributions are welcome — see [`CONTRIBUTING.md`](CONTRIBUTING.md). Licensed under the [MIT License](LICENSE).

> **Disclaimer:** ChatWithTender is an open-source assistive tool and does **not** constitute legal, financial, or procurement advice. Always verify every figure and clause against the official tender document.
