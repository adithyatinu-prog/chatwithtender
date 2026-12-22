"""Ensure docs, README, and qa.py constants match docs/eval_results.json."""

import json
from pathlib import Path

from chatwithtender.evals.run_eval import format_eval_table
from chatwithtender.pipelines.qa import MIN_TERM_OVERLAP_COUNT, MIN_TERM_OVERLAP_RATIO


def test_eval_tables_and_summary_facts_match_docs() -> None:
    results_path = Path("docs/eval_results.json")
    assert results_path.exists(), "docs/eval_results.json is missing; run make eval."

    payload = json.loads(results_path.read_text(encoding="utf-8"))
    expected_table = format_eval_table(payload["results"])
    facts = payload["summary_facts"]

    assert facts["min_term_overlap_count"] == MIN_TERM_OVERLAP_COUNT
    assert facts["min_term_overlap_ratio"] == MIN_TERM_OVERLAP_RATIO

    eval_md = Path("docs/EVALUATION.md").read_text(encoding="utf-8")
    readme_md = Path("README.md").read_text(encoding="utf-8")
    limits_md = Path("docs/KNOWN_LIMITATIONS.md").read_text(encoding="utf-8")

    assert expected_table in eval_md, "docs/EVALUATION.md table out of sync"
    assert expected_table in readme_md, "README.md table out of sync"

    para_total = facts["paraphrase_total"]
    para_lex = facts["paraphrase_lexical_false_abstentions"]
    para_off = facts["paraphrase_off_false_abstentions"]
    para_lex_str = f"{para_lex}/{para_total}"
    para_off_str = f"{para_off}/{para_total}"

    for doc_name, content in [
        ("docs/EVALUATION.md", eval_md),
        ("docs/KNOWN_LIMITATIONS.md", limits_md),
        ("README.md", readme_md),
    ]:
        assert f"MIN_TERM_OVERLAP_COUNT={MIN_TERM_OVERLAP_COUNT}" in content, doc_name
        assert f"MIN_TERM_OVERLAP_RATIO={MIN_TERM_OVERLAP_RATIO:.2f}" in content, doc_name
        assert para_lex_str in content, f"{doc_name} missing {para_lex_str}"
        assert para_off_str in content, f"{doc_name} missing {para_off_str}"
