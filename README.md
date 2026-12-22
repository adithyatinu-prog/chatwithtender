# ChatWithTender

**Ask questions about Indian government tender PDFs (GeM, CPPP/eProcure, State Portals) and get grounded answers with page-number citations.**

[![CI](https://github.com/adithyatinu-prog/chatwithtender/actions/workflows/ci.yml/badge.svg)](https://github.com/adithyatinu-prog/chatwithtender/actions/workflows/ci.yml)
[![CodeQL](https://github.com/adithyatinu-prog/chatwithtender/actions/workflows/codeql.yml/badge.svg)](https://github.com/adithyatinu-prog/chatwithtender/actions/workflows/codeql.yml)
![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)
![Python 3.11+](https://img.shields.io/badge/Python-3.11%2B-blue.svg)

---

## Demo

> Follow [`docs/DEMO_SCRIPT.md`](docs/DEMO_SCRIPT.md) for the 45-second walkthrough (upload, grounded Q&A with highlighted PDF page preview, abstention, summary, checklist, risks, and export). See [`docs/assets/README.md`](docs/assets/README.md) for the screenshot slots (`chat.png`, `summary.png`, `checklist.png`).

---

## The Problem

Indian government tenders are 40 to 200 pages of dense legal and technical text. Small suppliers and MSMEs miss clauses (EMD, eligibility, turnover, experience, document lists, penalties) and lose bids or money. Reading one tender properly takes 1 to 3 hours. ChatWithTender is designed to speed up first-pass review by tracing every extracted answer back to its page number.

---

## Key Features

- **Grounded Q&A with Page Citations:** Every claim cites a retrieved page number (`p.2`) and supporting quote; unanswerable questions return `"Not found in this document."`
- **Section- & Clause-Aware Chunking:** Preserves `SECTION` headers, clause numbers (`1.2`, `2.1`), and isolated markdown tables.
- **Hybrid Retrieval + Optional Reranking:** Combines local embeddings (`BAAI/bge-small-en-v1.5` via ChromaDB) and `rank_bm25` using Reciprocal Rank Fusion (`k=60`), with optional Cross-Encoder reranking.
- **Structured `TenderSummary`:** Multi-pass extraction of dates, EMD, MSME exemptions, turnover, eligibility, documents required, penalties, and evaluation method.
- **Bid Checklist & Risk Flags:** Auto-generates a 5-stage bid preparation checklist and flags potential risk clauses (short bid window, no price variation, unilateral termination, mandatory site visit).
- **Provider-Agnostic LLM Layer:** Supports local **Ollama** (no paid API), **Anthropic Claude**, and **OpenAI**.

---

## Benchmark Results

Evaluated via `make eval` (`python -m chatwithtender.evals.run_eval`) on `data/eval/gold_qa.jsonl` (**60 questions**: 50 answerable + 10 unanswerable). **Note:** The 5 sample tenders are **synthetic 6-page PDFs**, and this automated run uses the offline `MockLLMClient` (keyword-overlap stand-in) + `HashEmbedder` (no live LLM was evaluated here); Hit@6 on 6-page documents is an easy retrieval bar.

<!-- EVAL_TABLE_START -->
| Configuration | Gate | Hit@3 | Hit@6 | Citation Acc | Answer Acc | Abstention Acc | p50 (ms) | p95 (ms) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Vector only (450t) | `off` | 86.0% | 94.0% | 92.0% | 82.0% | 90.0% | 1.42 | 2.92 |
| BM25 only (450t) | `off` | 100.0% | 100.0% | 98.0% | 82.0% | 50.0% | 0.64 | 2.29 |
| Hybrid RRF (450t) | `off` | 94.0% | 100.0% | 98.0% | 88.0% | 50.0% | 2.38 | 4.62 |
| Hybrid RRF (250t) | `off` | 94.0% | 100.0% | 98.0% | 88.0% | 50.0% | 4.01 | 13.09 |
| Vector only (450t) | `lexical` | 86.0% | 94.0% | 90.0% | 80.0% | 100.0% | 2.49 | 11.8 |
| BM25 only (450t) | `lexical` | 100.0% | 100.0% | 96.0% | 80.0% | 100.0% | 0.89 | 4.48 |
| Hybrid RRF (450t) | `lexical` | 94.0% | 100.0% | 96.0% | 86.0% | 100.0% | 1.94 | 2.82 |
| Hybrid RRF (250t) | `lexical` | 94.0% | 100.0% | 96.0% | 86.0% | 100.0% | 1.34 | 2.27 |
<!-- EVAL_TABLE_END -->

On this synthetic dataset, Hybrid RRF (`k=60`) ties BM25-only on Hit@6 (100.0%) while edging ahead on Answer Accuracy (86.0% vs 80.0% with `lexical`, 88.0% vs 82.0% with `off`). Enabling `ABSTENTION_GATE=lexical` (`MIN_TERM_OVERLAP_COUNT=2` for >=3-term queries, `MIN_TERM_OVERLAP_RATIO=0.40`, tuned on this same 60-question set) raised abstention from 50.0% to 100.0% while lowering Answer Accuracy from 88.0% to 86.0% — and caused 8/10 false abstentions on paraphrased questions (`data/eval/paraphrase_qa.jsonl`, vs 1/10 with `off`). Therefore `ABSTENTION_GATE` defaults to `off` for real LLMs and `lexical` only for `mock`. See [`docs/EVALUATION.md`](docs/EVALUATION.md) and [`docs/KNOWN_LIMITATIONS.md`](docs/KNOWN_LIMITATIONS.md).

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

### Windows (PowerShell)
```powershell
python -m venv .venv
.venv\Scripts\activate
pip install -e ".[dev]"
copy .env.example .env
uvicorn chatwithtender.api.main:app --port 8000
# In a second terminal (with .venv activated):
streamlit run src/chatwithtender/ui/app.py
```

### macOS / Linux
```bash
pip install -e ".[dev]" && cp .env.example .env
make run   # Starts FastAPI at http://localhost:8000/docs
make ui    # Starts Streamlit UI at http://localhost:8501
```

### How to Run Without Any Paid API (Ollama)
```bash
ollama pull llama3.1:8b
# Set in .env: LLM_PROVIDER=ollama and LLM_MODEL=llama3.1:8b
```

### Using Claude or OpenAI
```bash
# Set in .env:
# LLM_PROVIDER=anthropic  (and ANTHROPIC_API_KEY=...)
# or
# LLM_PROVIDER=openai     (and OPENAI_API_KEY=...)
```

### Docker *(experimental — `docker build` passes in CI, `docker compose up` not yet tested end-to-end)*
```bash
docker compose up --build
```
API runs on `http://localhost:8000` and Streamlit UI on `http://localhost:8501`. Uses `.env` if present and sets `OLLAMA_HOST=http://host.docker.internal:11434`.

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
| `ABSTENTION_GATE` | `off` (live) / `lexical` (mock) | `lexical` or `off` (defaults to `off` for live LLMs, `lexical` for `mock`) |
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
│   ├── sample_tenders/ # 5 synthetic 6-page tender PDFs + SOURCES.md
│   └── eval/           # gold_qa.jsonl (60 questions)
├── docs/               # ARCHITECTURE, DECISIONS, EVALUATION, KNOWN_LIMITATIONS, THREAT_MODEL
└── tests/              # Unit, integration, eval-sync, and security tests
```

---

## Security

- **Upload Hardening:** Validates `application/pdf` MIME type, `%PDF-` magic bytes, 50 MB size limit, 300-page limit, encrypted PDF rejection, and character-count cap.
- **Path Traversal Prevention:** Files are stored under generated UUIDs (`<STORAGE_DIR>/<doc_id>/source.pdf`); `doc_id` is strictly validated.
- **Prompt Injection Defense:** Document text is wrapped in `<tender_context>` delimiters; system prompts instruct the LLM to ignore in-document instructions; all outputs are Pydantic-validated and HTML-escaped in the UI.
- **API & Supply-Chain Security:** Optional/production `API_KEY` auth, per-IP rate limiting, security headers, no `pickle`/`eval`/`shell=True`, plus CI `bandit`, `pip-audit`, `gitleaks`, and CodeQL. See [`SECURITY.md`](SECURITY.md) and [`docs/THREAT_MODEL.md`](docs/THREAT_MODEL.md).

---

## Evaluation & Honest Limitations

See [`docs/KNOWN_LIMITATIONS.md`](docs/KNOWN_LIMITATIONS.md) and [`docs/EVALUATION.md`](docs/EVALUATION.md) for full details:
- **Synthetic 6-page benchmark & Mock LLM:** Automated evals use 5 synthetic 6-page PDFs and `MockLLMClient`; real 40–200 page tenders and live LLMs have not yet been benchmarked.
- **Abstention trade-off:** `ABSTENTION_GATE=lexical` (`MIN_TERM_OVERLAP_COUNT=2`, `MIN_TERM_OVERLAP_RATIO=0.40`) raises abstention on the 60-question set (50.0% -> 100.0%) while lowering Answer Accuracy (88.0% -> 86.0%) and falsely abstaining on 8/10 paraphrased questions (`data/eval/paraphrase_qa.jsonl`, vs 1/10 with `off`). `ABSTENTION_GATE` defaults to `off` for live LLMs.
- **Scanned PDFs & Complex Tables:** Requires `ENABLE_OCR=true` with Tesseract + Poppler; merged-cell tables and non-English tenders are not yet well supported.

---

## Roadmap

See [`docs/ROADMAP.md`](docs/ROADMAP.md) for upcoming features (multi-document comparison, Hindi support, portal alerts, bid-draft generation, WhatsApp bot).

---

## Author

- **T Adithya**
- GitHub: [adithyatinu-prog](https://github.com/adithyatinu-prog)
- LinkedIn: [linkedin.com/in/t-adithya-05527543a](https://www.linkedin.com/in/t-adithya-05527543a)

---

## Contributing & License

Contributions are welcome — see [`CONTRIBUTING.md`](CONTRIBUTING.md). Licensed under the [MIT License](LICENSE).

> **Disclaimer:** ChatWithTender is an open-source assistive tool and does **not** constitute legal, financial, or procurement advice. Always verify every figure and clause against the official tender document.
