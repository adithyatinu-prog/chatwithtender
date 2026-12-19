# Threat Model

## Assets
1. **LLM API Keys** (`ANTHROPIC_API_KEY`, `OPENAI_API_KEY`, `API_KEY`)
2. **Uploaded Tender PDFs & Extracted Indexes** (`STORAGE_DIR`)
3. **Host Compute & LLM Credits**
4. **Answer Integrity** (preventing fabricated citations or injected instructions)

## Threats & Mitigations

| Threat | Vector | Mitigation |
| :--- | :--- | :--- |
| **Prompt Injection** | Malicious instructions hidden inside an uploaded tender PDF | Context wrapped in `<tender_context>` delimiters; system prompt explicitly instructs LLM to ignore in-document instructions; LLM has zero tool/network access; outputs validated with Pydantic; UI HTML-escapes rendered text. |
| **Malicious / Bomb PDFs** | Non-PDF disguised as `.pdf`, oversized file, 1000+ pages, encrypted PDF, decompression bomb | Verify `application/pdf` + `%PDF-` magic bytes; enforce `MAX_UPLOAD_MB` (50 MB), `MAX_PAGES` (300), `MAX_EXTRACTED_CHARS` (5M), and reject encrypted PDFs. |
| **Path Traversal** | Crafted upload filename (`../../etc/passwd`) or `doc_id` | Never use user filenames on disk; store as `<uuid>/source.pdf`; validate `doc_id` against `^[a-f0-9]{12}$` and resolve paths inside `STORAGE_DIR`. |
| **Secret Leakage** | API keys committed to git or printed in logs/errors | `.gitignore` + `gitleaks` pre-commit/CI; log filter redacts `sk-*` and `Bearer` tokens; generic 500 error responses. |
| **API / Credit Abuse** | Unauthenticated flooding of `/ask` or `/documents` | `API_KEY` required when `ENV=production`; per-IP sliding-window rate limiter; Pydantic input length limits; LLM timeouts. |
| **Unsafe Deserialization** | `pickle` / `yaml.load` / `eval` | Zero `pickle`, `eval`, `exec`, or `shell=True`; BM25 and caches persisted as UTF-8 JSON. |
