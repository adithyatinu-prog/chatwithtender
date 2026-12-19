"""Evaluation metrics for retrieval hit@k, citation accuracy, answer correctness, and abstention."""

import re
import statistics

_COMMA_IN_NUM_RE = re.compile(r"(?<=\d),(?=\d)")


def normalize_for_match(text: str) -> str:
    """Normalize text and Indian/international comma-separated numbers for matching."""
    cleaned = _COMMA_IN_NUM_RE.sub("", text.lower())
    return re.sub(r"\s+", " ", cleaned).strip()


def retrieval_hit_at_k(retrieved_pages: list[int], expected_pages: list[int], k: int) -> bool:
    """Return True if any expected page appears in the top-k retrieved chunks."""
    if not expected_pages:
        return True
    top_pages = set(retrieved_pages[:k])
    return bool(top_pages & set(expected_pages))


def citation_page_accuracy(cited_pages: list[int], expected_pages: list[int]) -> bool:
    """Return True if cited pages overlap with expected pages."""
    if not expected_pages:
        return len(cited_pages) == 0
    return bool(set(cited_pages) & set(expected_pages))


def answer_keyword_correctness(answer: str, expected_keywords: list[str]) -> bool:
    """Return True if at least half (and >=1) expected keywords appear in normalized answer."""
    if not expected_keywords:
        return True
    norm_ans = normalize_for_match(answer)
    hits = sum(1 for kw in expected_keywords if normalize_for_match(kw) in norm_ans)
    required = max(1, (len(expected_keywords) + 1) // 2)
    return hits >= required


def abstention_correct(found: bool, answer: str) -> bool:
    """Return True if the system correctly abstained on an unanswerable question."""
    return (not found) or ("not found in this document" in answer.lower())


def percentile(values: list[float], pct: float) -> float:
    """Compute percentile (0..100) for a list of floats."""
    if not values:
        return 0.0
    if len(values) == 1:
        return values[0]
    ordered = sorted(values)
    idx = (len(ordered) - 1) * (pct / 100.0)
    lo = int(idx)
    hi = min(lo + 1, len(ordered) - 1)
    frac = idx - lo
    return ordered[lo] * (1.0 - frac) + ordered[hi] * frac


def summarize_latencies(latencies_ms: list[float]) -> tuple[float, float]:
    """Return (p50_ms, p95_ms)."""
    if not latencies_ms:
        return 0.0, 0.0
    return round(statistics.median(latencies_ms), 2), round(percentile(latencies_ms, 95.0), 2)
