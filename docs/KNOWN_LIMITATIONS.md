# Known Limitations

1. **Synthetic 6-page benchmark:** The 5 sample PDFs in `data/sample_tenders/` are synthetic 6-page documents (~24 chunks each). Real 40–200 page GeM/CPPP tenders have not yet been benchmarked end-to-end.
2. **Offline Mock LLM baseline:** Automated CI and `make eval` currently report numbers using `MockLLMClient` (keyword-overlap stand-in) and `HashEmbedder`, not live semantic LLM evaluations (Ollama, Claude, or OpenAI).
3. **Abstention precision/recall trade-off:** The pre-generation lexical abstention gate (`MIN_TERM_OVERLAP_COUNT=2`, `MIN_TERM_OVERLAP_RATIO=0.35`) was tuned on the 60-question gold set; it raises abstention to 100% on that set but can falsely abstain on paraphrased answerable questions (reducing answer accuracy from 88% to 78%).
4. **Optional OCR & complex tables:** Scanned PDFs require `ENABLE_OCR=true` with Tesseract + Poppler installed; multi-column scans and merged-cell BoQ tables can lose structure.
5. **Regional languages:** Currently built for English tenders; Hindi and regional-language tenders require additional OCR language packs and multilingual embeddings.
6. **Docker setup:** `Dockerfile` and `docker-compose.yml` are verified to build in CI (`docker build .`), but full `docker compose up` runtime has not yet been tested end-to-end in a local Docker Desktop environment.
