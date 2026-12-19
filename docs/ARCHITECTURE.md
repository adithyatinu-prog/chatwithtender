# Architecture

ChatWithTender is a modular, local-first RAG pipeline built for Indian government tender PDFs.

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

## 6-Step Pipeline Flow

1. **Ingest & Validate:** Verify `%PDF-` magic bytes, size/page limits, and extract per-page text (PyMuPDF) and tables (pdfplumber), with optional Tesseract OCR for scanned pages.
2. **Clean & Section:** Remove repeated headers/footers/page numbers, repair broken hyphenation, and detect Indian tender headings and clause numbers (`1.2`, `SECTION II`, `ANNEXURE A`).
3. **Chunk & Index:** Build sentence-aligned chunks (250–450 tokens, 15% overlap on splits), isolate markdown tables, prepend section breadcrumbs, and persist embeddings + BM25 under `storage/<doc_id>/`.
4. **Hybrid Retrieval:** Merge top-20 vector hits and top-20 BM25 hits via Reciprocal Rank Fusion (`k=60`), with optional Cross-Encoder reranking to top-6.
5. **Grounded Generation:** Wrap retrieved chunks in `<tender_context>` delimiters with strict anti-injection and JSON schema instructions.
6. **Citation Validation & Abstention:** Drop any cited page not present in the retrieved context; if no valid citations remain or `found=false`, return `"Not found in this document."`
