# LinkedIn Post Draft

Indian government tenders are 40 to 200 pages of dense legal & technical clauses. For MSMEs and small suppliers, reading one properly takes 1–3 hours—and missing a single EMD, turnover, or penalty clause can cost a bid.

I built **ChatWithTender**: an open-source, local-first RAG tool for GeM / CPPP / State tender PDFs that provides grounded Q&A with page-number citations, a structured summary, a bid checklist, and risk flags.

**3 engineering lessons from building it:**
1. **Chunk by clause, not fixed character windows:** Detecting `SECTION` headers and `1.2` clause numbers (and isolating markdown tables) keeps financial & eligibility rules intact with exact page provenance.
2. **Hybrid retrieval (Vector + BM25 via RRF) helps on exact tender tokens:** Queries depend on terms like `EMD`, `Udyam`, `QCBS`, and `INR` figures. On our 60-question benchmark across **5 synthetic 6-page tenders** (offline mock LLM baseline), Hybrid RRF achieved **100.0% Hit@6**, **96.0% Citation Accuracy**, **86.0% Answer Accuracy**, and **100.0% Abstention Accuracy** (thresholds tuned on the same 60 questions).
3. **Lexical abstention gates fail on paraphrased questions:** Our strict lexical gate raised unanswerable abstention from 50.0% to 100.0% on the 60-question set, but falsely abstained on **8/10** paraphrased questions (vs **1/10** with the gate off)—so the gate defaults to `off` for live LLMs. Next step: evaluate with a live LLM on real tenders.

Stack: Python 3.11, FastAPI, Streamlit, PyMuPDF, pdfplumber, ChromaDB, rank-bm25, Ollama / Claude / OpenAI, Docker, GitHub Actions.

Check it out on GitHub (MIT licensed):
https://github.com/adithyatinu-prog/chatwithtender

#OpenSource #RAG #LLM #Python #FastAPI #AI #GovTech #BuildInPublic
