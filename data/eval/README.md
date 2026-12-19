# Gold QA Evaluation Dataset

`gold_qa.jsonl` contains 60 evaluation questions across 5 sample Indian government tender PDFs in `data/sample_tenders/`:
- 50 answerable questions (10 per tender) covering amounts, dates, eligibility lists, yes/no rules, and penalty/commercial clauses.
- 10 unanswerable questions (`"type": "not-in-doc"`) to measure abstention accuracy and hallucination resistance.

## Schema

Each line is a JSON object:
```json
{
  "doc": "gem_laptops_2026.pdf",
  "question": "What is the EMD amount?",
  "expected_keywords": ["4,80,000"],
  "expected_pages": [2],
  "type": "amount"
}
```

Run `make eval` (or `python -m chatwithtender.evals.run_eval`) to benchmark retrieval modes and generate `docs/EVALUATION.md`.
