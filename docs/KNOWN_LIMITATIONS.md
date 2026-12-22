# Known Limitations

1. **Synthetic 6-page benchmark:** The 5 sample PDFs in `data/sample_tenders/` are synthetic 6-page documents (~24 chunks each). Real 40–200 page GeM/CPPP tenders have not yet been benchmarked end-to-end.
2. **Offline Mock LLM baseline:** Automated CI and `make eval` currently report numbers using `MockLLMClient` (keyword-overlap stand-in) and `HashEmbedder`, not live semantic LLM evaluations (Ollama, Claude, or OpenAI).
3. **Abstention precision/recall trade-off:** `ABSTENTION_GATE=lexical` (`MIN_TERM_OVERLAP_COUNT=2` for >=3-term queries, `MIN_TERM_OVERLAP_RATIO=0.40`, tuned on the 60-question `gold_qa.jsonl` set) raises abstention from 50.0% to 100.0% on that set while lowering Answer Accuracy from 88.0% to 86.0%. On `data/eval/paraphrase_qa.jsonl`, `lexical` falsely abstained on **8/10** paraphrased questions (vs **1/10** with `off`). For this reason, `ABSTENTION_GATE` defaults to `off` for live LLMs and `lexical` only for `mock`.
4. **Optional OCR & complex tables:** Scanned PDFs require `ENABLE_OCR=true` with Tesseract + Poppler installed; multi-column scans and merged-cell BoQ tables can lose structure.
5. **Regional languages:** Currently built for English tenders; Hindi and regional-language tenders require additional OCR language packs and multilingual embeddings.
6. **Docker setup:** `Dockerfile` builds in CI (`docker build .`), but full `docker compose up` runtime has not yet been tested end-to-end in a local Docker Desktop environment.
