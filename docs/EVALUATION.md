# Evaluation Report

- **Commit:** `bc178c9`
- **Evaluated at:** 2026-12-22 13:07 UTC
- **Dataset:** `data/eval/gold_qa.jsonl (60 questions across 5 synthetic 6-page PDFs)`
- **Paraphrase Set:** `data/eval/paraphrase_qa.jsonl (10 paraphrased answerable questions)`
- **LLM / Embedder:** MockLLMClient (offline keyword-overlap stand-in; no live LLM evaluated) + `HashEmbedder`

> **Honest scope:** The 5 sample tenders are **synthetic 6-page PDFs**, and this run uses the offline `MockLLMClient` (no live Ollama/Claude/OpenAI run was available in this environment). Hit@6 on 6-page documents is an easy retrieval bar.

## Retrieval & QA Comparison (`ABSTENTION_GATE=off` vs `lexical`)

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

## Abstention Gate Before / After & Paraphrase Trade-Off

- **`ABSTENTION_GATE=off` (Hybrid RRF 450t):** Abstention Acc = **50.0%**, Answer Acc = **88.0%**, Citation Acc = **98.0%**.
- **`ABSTENTION_GATE=lexical` (Hybrid RRF 450t):** With `MIN_TERM_OVERLAP_COUNT=2` (for >=3-term queries) and `MIN_TERM_OVERLAP_RATIO=0.40`, Abstention Acc rose to **100.0%**, while Answer Acc moved from **88.0%** to **86.0%**.
- **Paraphrased questions (`data/eval/paraphrase_qa.jsonl`, 10 questions):** `ABSTENTION_GATE=lexical` falsely abstained on **8/10** paraphrased questions, vs **1/10** with `ABSTENTION_GATE=off`. Because of this, `ABSTENTION_GATE` defaults to **`off`** for live LLMs (Ollama, Claude, OpenAI) and **`lexical`** only for `LLM_PROVIDER=mock`.
- **Disclosure:** These thresholds were tuned on the same 60-question `gold_qa.jsonl` set, so abstention accuracy on this set may be optimistic.

## Failure Analysis (`Hybrid RRF 450t`, `lexical`)

Observed 7 failure(s):

- [gem_laptops_2026.pdf] Q: What is the EMD amount? (hit@6=True, cit=True, ans=False)
- [gem_laptops_2026.pdf] Q: What documents are required to be uploaded? (hit@6=True, cit=True, ans=False)
- [karnataka_hospital_cctv_2026.pdf] Q: What is the Tender ID? (hit@6=True, cit=False, ans=False)
- [karnataka_hospital_cctv_2026.pdf] Q: What camera resolution and retention are specified? (hit@6=True, cit=False, ans=False)
- [railtel_campus_wifi_2026.pdf] Q: What is the RailTel tender number? (hit@6=True, cit=True, ans=False)
- [railtel_campus_wifi_2026.pdf] Q: What solvency certificate amount is required? (hit@6=True, cit=True, ans=False)
- [nic_cloud_soc_services_2026.pdf] Q: What is the EMD amount? (hit@6=True, cit=True, ans=False)

## Limitations of This Benchmark

- **Tiny, synthetic corpus:** 5 synthetic 6-page PDFs (~24 chunks each) instead of real 40–200 page GeM/CPPP tenders.
- **Mock LLM & hash embedder:** Measures retrieval/citation plumbing and keyword grounding rather than live semantic comprehension by Claude, GPT, or Llama.
- **Retrieval-level bar:** Hit@6 on a 6-page document is much easier than Hit@6 on a 150-page tender.
- **Self-tuned gate:** The lexical abstention gate thresholds were selected on this same 60-question set.
