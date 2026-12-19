# LinkedIn Post Draft

Indian government tenders are 40 to 200 pages of dense legal & technical clauses. For MSMEs and small suppliers, reading one properly takes 1–3 hours—and missing a single EMD, turnover, or penalty clause can cost a bid.

So I built **ChatWithTender**: an open-source, local-first RAG tool that turns any GeM / CPPP / State tender PDF into grounded Q&A with page-number citations, a structured summary, a bid checklist, and risk flags in under a minute.

**3 engineering lessons from building it:**
1. **Chunk by clause, not fixed character windows:** Detecting `SECTION` headers and `1.2` clause numbers (and isolating markdown tables) keeps financial & eligibility rules intact with exact page provenance.
2. **Hybrid retrieval (Vector + BM25 via RRF) beats vector-only:** Tender queries rely on exact tokens (`EMD`, `Udyam`, `QCBS`, `INR 4,80,000`). Hybrid RRF hit **100% Hit@6** and **98% Citation Accuracy** on our 60-question benchmark (vs 94% / 92% vector-only).
3. **Abstention evals matter as much as accuracy:** Every answer is validated against retrieved page IDs; ungrounded claims are stripped and unanswerable questions return *"Not found in this document."*

Stack: Python 3.11, FastAPI, Streamlit, PyMuPDF, pdfplumber, ChromaDB, rank-bm25, Ollama / Claude / OpenAI, Docker, GitHub Actions.

Check it out on GitHub (MIT licensed):
<REPO_URL>

#OpenSource #RAG #LLM #Python #FastAPI #AI #GovTech #BuildInPublic
