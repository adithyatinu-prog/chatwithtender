"""Ensure README.md and docs/EVALUATION.md match docs/eval_results.json exactly."""

import json
from pathlib import Path

from chatwithtender.evals.run_eval import format_eval_table


def test_eval_tables_match_eval_results_json() -> None:
    results_path = Path("docs/eval_results.json")
    assert results_path.exists(), "docs/eval_results.json is missing; run make eval."

    payload = json.loads(results_path.read_text(encoding="utf-8"))
    expected_table = format_eval_table(payload["results"])

    eval_md = Path("docs/EVALUATION.md").read_text(encoding="utf-8")
    readme_md = Path("README.md").read_text(encoding="utf-8")

    assert expected_table in eval_md, (
        "docs/EVALUATION.md table is out of sync with eval_results.json"
    )
    assert expected_table in readme_md, "README.md table is out of sync with eval_results.json"
