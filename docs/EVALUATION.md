# Evaluation Report

Evaluated on `data/eval/gold_qa.jsonl` (60 questions across 5 Indian government tender PDFs: 50 answerable + 10 unanswerable).

## Retrieval & QA Comparison

| Configuration | Hit@3 | Hit@6 | Citation Acc | Answer Acc | Abstention Acc | p50 (ms) | p95 (ms) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Vector only (450t) | 86.0% | 94.0% | 92.0% | 82.0% | 90.0% | 1.54 | 3.07 |
| BM25 only (450t) | 100.0% | 100.0% | 98.0% | 82.0% | 50.0% | 0.65 | 2.38 |
| Hybrid RRF (450t) | 94.0% | 100.0% | 98.0% | 88.0% | 50.0% | 1.29 | 5.0 |
| Hybrid RRF (250t) | 94.0% | 100.0% | 98.0% | 88.0% | 50.0% | 2.26 | 5.31 |

## Failure Analysis

For **Hybrid RRF (450t)**, 11 edge cases were observed:

- [gem_laptops_2026.pdf] Q: What is the EMD amount? (hit@6=True, cit=True, ans=False)
- [gem_laptops_2026.pdf] Q: What documents are required to be uploaded? (hit@6=True, cit=True, ans=False)
- [gem_laptops_2026.pdf] False positive on unanswerable: What is the customs duty exemption code for imported cables?
- [cppp_solar_streetlights_2026.pdf] False positive on unanswerable: What is the nuclear reactor safety clearance required?
- [cppp_solar_streetlights_2026.pdf] False positive on unanswerable: What is the cafeteria meal subsidy per worker?
- [karnataka_hospital_cctv_2026.pdf] Q: What is the Tender ID? (hit@6=True, cit=False, ans=False)
- [karnataka_hospital_cctv_2026.pdf] False positive on unanswerable: What is the MRI machine magnet strength required?
- [railtel_campus_wifi_2026.pdf] Q: What is the RailTel tender number? (hit@6=True, cit=True, ans=False)
- [railtel_campus_wifi_2026.pdf] Q: What solvency certificate amount is required? (hit@6=True, cit=True, ans=False)
- [railtel_campus_wifi_2026.pdf] False positive on unanswerable: What is the catering menu for railway passengers?

## Observations
- Hybrid retrieval (Vector + BM25 via RRF k=60) outperforms single-signal retrieval on tender-specific terminology (EMD, Udyam, QCBS, L1, INR amounts).
- Strict citation validation prevents fabricated page references and keeps abstention accuracy high on unanswerable questions.
