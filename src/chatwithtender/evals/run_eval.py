"""Evaluation runner outputting docs/eval_results.json, docs/EVALUATION.md, and README table."""

import json
import subprocess
import tempfile
from dataclasses import asdict, dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Literal

from chatwithtender.config import Settings, get_settings
from chatwithtender.evals.metrics import (
    abstention_correct,
    answer_keyword_correctness,
    citation_page_accuracy,
    retrieval_hit_at_k,
    summarize_latencies,
)
from chatwithtender.ingestion.chunker import chunk_pages
from chatwithtender.ingestion.cleaner import clean_pages
from chatwithtender.ingestion.pdf_loader import load_pdf
from chatwithtender.llm.base import LLMClient, get_llm_client
from chatwithtender.llm.mock_client import MockLLMClient
from chatwithtender.pipelines.qa import (
    MIN_TERM_OVERLAP_COUNT,
    MIN_TERM_OVERLAP_RATIO,
    ask_question,
)
from chatwithtender.retrieval.bm25_index import BM25Index
from chatwithtender.retrieval.embeddings import get_embedder
from chatwithtender.retrieval.hybrid import HybridRetriever
from chatwithtender.retrieval.reranker import CrossEncoderReranker
from chatwithtender.retrieval.vector_store import VectorStore


@dataclass
class EvalConfig:
    """Single evaluation configuration."""

    name: str
    retrieval_mode: str
    enable_rerank: bool
    max_tokens: int
    abstention_gate: Literal["lexical", "off"]


@dataclass
class EvalResult:
    """Aggregated evaluation metrics for a configuration."""

    config_name: str
    abstention_gate: str
    total_questions: int
    hit_at_3: float
    hit_at_6: float
    citation_acc: float
    answer_acc: float
    abstention_acc: float
    p50_ms: float
    p95_ms: float
    failures: list[str]


def _git_state() -> tuple[str, bool]:
    try:
        sha = subprocess.check_output(["git", "rev-parse", "--short", "HEAD"], text=True).strip()
        dirty = bool(subprocess.check_output(["git", "status", "--porcelain"], text=True).strip())
        return sha, dirty
    except Exception:  # noqa: BLE001
        return "unknown", True


def load_jsonl(path: Path) -> list[dict[str, object]]:
    """Load JSONL evaluation records."""
    return [
        json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()
    ]


def _build_retrievers(
    records: list[dict[str, object]],
    tenders_dir: Path,
    max_tokens: int,
    enable_rerank: bool,
    settings: Settings,
    tmp_root: Path,
) -> dict[str, HybridRetriever]:
    embedder = get_embedder(settings.embedding_model)
    retrievers: dict[str, HybridRetriever] = {}
    doc_names = sorted({str(r["doc"]) for r in records})
    for idx, doc_name in enumerate(doc_names):
        pdf_path = tenders_dir / doc_name
        doc_id = f"evaldoc{idx:04d}_{max_tokens}"
        pages = clean_pages(load_pdf(pdf_path, settings=settings))
        chunks = chunk_pages(
            pages,
            doc_id=doc_id,
            source_file=doc_name,
            target_tokens=int(max_tokens * 0.78),
            max_tokens=max_tokens,
        )
        vs = VectorStore(tmp_root / doc_id / "chroma", doc_id=doc_id, embedder=embedder)
        vs.add_chunks(chunks)
        bm25 = BM25Index(chunks)
        reranker = CrossEncoderReranker() if enable_rerank else None
        retrievers[doc_name] = HybridRetriever(vector_store=vs, bm25_index=bm25, reranker=reranker)
    return retrievers


def evaluate_config(
    eval_cfg: EvalConfig,
    records: list[dict[str, object]],
    tenders_dir: Path,
    llm: LLMClient,
    settings: Settings,
) -> EvalResult:
    """Run all gold questions for one retrieval/chunking/gate configuration."""
    with tempfile.TemporaryDirectory() as tmpdir:
        retrievers = _build_retrievers(
            records=records,
            tenders_dir=tenders_dir,
            max_tokens=eval_cfg.max_tokens,
            enable_rerank=eval_cfg.enable_rerank,
            settings=settings,
            tmp_root=Path(tmpdir),
        )

        answerable_hits3: list[bool] = []
        answerable_hits6: list[bool] = []
        cit_accs: list[bool] = []
        ans_accs: list[bool] = []
        abs_accs: list[bool] = []
        latencies: list[float] = []
        failures: list[str] = []

        for row in records:
            doc_name = str(row["doc"])
            question = str(row["question"])
            expected_keywords = [str(k) for k in (row.get("expected_keywords") or [])]  # type: ignore[attr-defined]
            expected_pages = [int(p) for p in (row.get("expected_pages") or [])]  # type: ignore[attr-defined]
            q_type = str(row.get("type", ""))

            resp = ask_question(
                question=question,
                retriever=retrievers[doc_name],
                llm=llm,
                settings=settings,
                enable_rerank=eval_cfg.enable_rerank,
                retrieval_mode=eval_cfg.retrieval_mode,
                abstention_gate=eval_cfg.abstention_gate,
            )
            latencies.append(resp.latency_ms)

            if q_type == "not-in-doc":
                ok = abstention_correct(resp.found, resp.answer)
                abs_accs.append(ok)
                if not ok:
                    failures.append(f"[{doc_name}] False positive on unanswerable: {question}")
            else:
                ret_pages = [s.chunk.page_start for s in resp.sources]
                h3 = retrieval_hit_at_k(ret_pages, expected_pages, 3)
                h6 = retrieval_hit_at_k(ret_pages, expected_pages, 6)
                c_ok = citation_page_accuracy([c.page for c in resp.citations], expected_pages)
                a_ok = answer_keyword_correctness(resp.answer, expected_keywords)

                answerable_hits3.append(h3)
                answerable_hits6.append(h6)
                cit_accs.append(c_ok)
                ans_accs.append(a_ok)
                if not (h6 and c_ok and a_ok):
                    failures.append(
                        f"[{doc_name}] Q: {question} (hit@6={h6}, cit={c_ok}, ans={a_ok})"
                    )

    def _pct(flags: list[bool]) -> float:
        return round(100.0 * sum(flags) / len(flags), 1) if flags else 0.0

    p50, p95 = summarize_latencies(latencies)
    return EvalResult(
        config_name=eval_cfg.name,
        abstention_gate=eval_cfg.abstention_gate,
        total_questions=len(records),
        hit_at_3=_pct(answerable_hits3),
        hit_at_6=_pct(answerable_hits6),
        citation_acc=_pct(cit_accs),
        answer_acc=_pct(ans_accs),
        abstention_acc=_pct(abs_accs),
        p50_ms=p50,
        p95_ms=p95,
        failures=failures,
    )


def evaluate_paraphrases(
    paraphrase_records: list[dict[str, object]],
    tenders_dir: Path,
    llm: LLMClient,
    settings: Settings,
) -> dict[str, dict[str, object]]:
    """Run paraphrased answerable questions in both abstention_gate=lexical and off modes."""
    with tempfile.TemporaryDirectory() as tmpdir:
        retrievers = _build_retrievers(
            records=paraphrase_records,
            tenders_dir=tenders_dir,
            max_tokens=450,
            enable_rerank=False,
            settings=settings,
            tmp_root=Path(tmpdir),
        )
        modes: dict[str, dict[str, object]] = {}
        for gate in ("lexical", "off"):
            false_abstentions = 0
            answered_correctly = 0
            missed_questions: list[str] = []
            for row in paraphrase_records:
                doc_name = str(row["doc"])
                question = str(row["question"])
                expected_keywords = [str(k) for k in (row.get("expected_keywords") or [])]  # type: ignore[attr-defined]
                resp = ask_question(
                    question=question,
                    retriever=retrievers[doc_name],
                    llm=llm,
                    settings=settings,
                    retrieval_mode="hybrid",
                    abstention_gate=gate,
                )
                if not resp.found:
                    false_abstentions += 1
                    missed_questions.append(question)
                elif answer_keyword_correctness(resp.answer, expected_keywords):
                    answered_correctly += 1
            modes[gate] = {
                "total": len(paraphrase_records),
                "false_abstentions": false_abstentions,
                "answered_correctly": answered_correctly,
                "missed_questions": missed_questions,
            }
        return modes


def format_eval_table(results: list[dict[str, object]]) -> str:
    """Format evaluation results into a canonical Markdown table."""
    lines = [
        "| Configuration | Gate | Hit@3 | Hit@6 | Citation Acc | Answer Acc | "
        "Abstention Acc | p50 (ms) | p95 (ms) |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    for r in results:
        lines.append(
            f"| {r['config_name']} | `{r['abstention_gate']}` | {r['hit_at_3']}% | "
            f"{r['hit_at_6']}% | {r['citation_acc']}% | {r['answer_acc']}% | "
            f"{r['abstention_acc']}% | {r['p50_ms']} | {r['p95_ms']} |"
        )
    return "\n".join(lines)


def write_eval_json(
    results: list[EvalResult],
    paraphrase_modes: dict[str, dict[str, object]],
    output_path: Path,
    commit_sha: str,
    git_dirty: bool,
) -> dict[str, object]:
    """Persist structured evaluation results and summary_facts to docs/eval_results.json."""
    res_dicts = [asdict(r) for r in results]
    hyb_lex = next(
        r
        for r in res_dicts
        if r["config_name"] == "Hybrid RRF (450t)" and r["abstention_gate"] == "lexical"
    )
    hyb_off = next(
        r
        for r in res_dicts
        if r["config_name"] == "Hybrid RRF (450t)" and r["abstention_gate"] == "off"
    )
    lex_para = paraphrase_modes["lexical"]
    off_para = paraphrase_modes["off"]
    assert isinstance(lex_para, dict) and isinstance(off_para, dict)

    summary_facts = {
        "min_term_overlap_count": MIN_TERM_OVERLAP_COUNT,
        "min_term_overlap_ratio": MIN_TERM_OVERLAP_RATIO,
        "hybrid_off": {
            "hit_at_3": hyb_off["hit_at_3"],
            "hit_at_6": hyb_off["hit_at_6"],
            "citation_acc": hyb_off["citation_acc"],
            "answer_acc": hyb_off["answer_acc"],
            "abstention_acc": hyb_off["abstention_acc"],
        },
        "hybrid_lexical": {
            "hit_at_3": hyb_lex["hit_at_3"],
            "hit_at_6": hyb_lex["hit_at_6"],
            "citation_acc": hyb_lex["citation_acc"],
            "answer_acc": hyb_lex["answer_acc"],
            "abstention_acc": hyb_lex["abstention_acc"],
        },
        "paraphrase_total": lex_para["total"],
        "paraphrase_lexical_false_abstentions": lex_para["false_abstentions"],
        "paraphrase_off_false_abstentions": off_para["false_abstentions"],
    }

    payload: dict[str, object] = {
        "commit_sha": commit_sha,
        "git_dirty": git_dirty,
        "evaluated_at": datetime.now(UTC).strftime("%Y-%m-%d %H:%M UTC"),
        "dataset": "data/eval/gold_qa.jsonl (60 questions across 5 synthetic 6-page PDFs)",
        "paraphrase_dataset": "data/eval/paraphrase_qa.jsonl (10 paraphrased answerable questions)",
        "llm_mode": "MockLLMClient (offline keyword-overlap stand-in; no live LLM evaluated)",
        "embedder_mode": "HashEmbedder",
        "summary_facts": summary_facts,
        "results": res_dicts,
        "paraphrase_results": paraphrase_modes,
    }
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    return payload


def write_evaluation_report(payload: dict[str, object], output_path: Path) -> None:
    """Write markdown evaluation report to docs/EVALUATION.md from eval_results.json."""
    raw_results = payload["results"]
    facts = payload["summary_facts"]
    assert isinstance(raw_results, list) and isinstance(facts, dict)

    table_md = format_eval_table(raw_results)
    hyb_off = facts["hybrid_off"]
    hyb_lex = facts["hybrid_lexical"]
    assert isinstance(hyb_off, dict) and isinstance(hyb_lex, dict)

    dirty_note = " (dirty working tree)" if payload.get("git_dirty") else ""
    para_total = facts["paraphrase_total"]
    para_lex_miss = facts["paraphrase_lexical_false_abstentions"]
    para_off_miss = facts["paraphrase_off_false_abstentions"]

    hybrid_res = next(
        r
        for r in raw_results
        if r["config_name"] == "Hybrid RRF (450t)" and r["abstention_gate"] == "lexical"
    )
    failures = hybrid_res.get("failures", [])

    lines = [
        "# Evaluation Report",
        "",
        f"- **Commit:** `{payload['commit_sha']}`{dirty_note}",
        f"- **Evaluated at:** {payload['evaluated_at']}",
        f"- **Dataset:** `{payload['dataset']}`",
        f"- **Paraphrase Set:** `{payload['paraphrase_dataset']}`",
        f"- **LLM / Embedder:** {payload['llm_mode']} + `{payload['embedder_mode']}`",
        "",
        "> **Honest scope:** The 5 sample tenders are **synthetic 6-page PDFs**, and this run uses "
        "the offline `MockLLMClient` (no live Ollama/Claude/OpenAI run was available in this "
        "environment). Hit@6 on 6-page documents is an easy retrieval bar.",
        "",
        "## Retrieval & QA Comparison (`ABSTENTION_GATE=off` vs `lexical`)",
        "",
        table_md,
        "",
        "## Abstention Gate Before / After & Paraphrase Trade-Off",
        "",
        f"- **`ABSTENTION_GATE=off` (Hybrid RRF 450t):** Abstention Acc = "
        f"**{hyb_off['abstention_acc']}%**, Answer Acc = **{hyb_off['answer_acc']}%**, "
        f"Citation Acc = **{hyb_off['citation_acc']}%**.",
        f"- **`ABSTENTION_GATE=lexical` (Hybrid RRF 450t):** With "
        f"`MIN_TERM_OVERLAP_COUNT={facts['min_term_overlap_count']}` (for >=3-term queries) and "
        f"`MIN_TERM_OVERLAP_RATIO={facts['min_term_overlap_ratio']:.2f}`, Abstention Acc rose to "
        f"**{hyb_lex['abstention_acc']}%**, while Answer Acc moved from "
        f"**{hyb_off['answer_acc']}%** to **{hyb_lex['answer_acc']}%**.",
        f"- **Paraphrased questions (`data/eval/paraphrase_qa.jsonl`, {para_total} questions):** "
        f"`ABSTENTION_GATE=lexical` falsely abstained on **{para_lex_miss}/{para_total}** "
        f"paraphrased questions, vs **{para_off_miss}/{para_total}** with `ABSTENTION_GATE=off`. "
        "Because of this, `ABSTENTION_GATE` defaults to **`off`** for live LLMs (Ollama, Claude, "
        "OpenAI) and **`lexical`** only for `LLM_PROVIDER=mock`.",
        "- **Disclosure:** These thresholds were tuned on the same 60-question `gold_qa.jsonl` "
        "set, so abstention accuracy on this set may be optimistic.",
        "",
        "## Failure Analysis (`Hybrid RRF 450t`, `lexical`)",
        "",
        f"Observed {len(failures)} failure(s):",
        "",
    ]
    if not failures:
        lines.append("- No failures recorded in this run.")
    else:
        for fail in failures[:10]:
            lines.append(f"- {fail}")

    lines.extend(
        [
            "",
            "## Limitations of This Benchmark",
            "",
            "- **Tiny, synthetic corpus:** 5 synthetic 6-page PDFs (~24 chunks each) instead of "
            "real 40–200 page GeM/CPPP tenders.",
            "- **Mock LLM & hash embedder:** Measures retrieval/citation plumbing and keyword "
            "grounding rather than live semantic comprehension by Claude, GPT, or Llama.",
            "- **Retrieval-level bar:** Hit@6 on a 6-page document is much easier than Hit@6 on "
            "a 150-page tender.",
            "- **Self-tuned gate:** The lexical abstention gate thresholds were selected on this "
            "same 60-question set.",
        ]
    )
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def update_readme_eval_table(payload: dict[str, object], readme_path: Path) -> None:
    """Update the canonical evaluation table in README.md between markers."""
    if not readme_path.exists():
        return
    raw_results = payload["results"]
    assert isinstance(raw_results, list)
    table_md = format_eval_table(raw_results)
    start_marker = "<!-- EVAL_TABLE_START -->"
    end_marker = "<!-- EVAL_TABLE_END -->"
    text = readme_path.read_text(encoding="utf-8")
    if start_marker in text and end_marker in text:
        before = text.split(start_marker, 1)[0]
        after = text.split(end_marker, 1)[1]
        updated = f"{before}{start_marker}\n{table_md}\n{end_marker}{after}"
        readme_path.write_text(updated, encoding="utf-8")


def main() -> int:
    """Run evaluation suite, write docs/eval_results.json, docs/EVALUATION.md, and README."""
    settings = get_settings()
    records = load_jsonl(Path("data/eval/gold_qa.jsonl"))
    para_records = load_jsonl(Path("data/eval/paraphrase_qa.jsonl"))
    tenders_dir = Path("data/sample_tenders")

    try:
        llm: LLMClient = (
            MockLLMClient()
            if settings.llm_provider in {"mock", "ollama"}
            else get_llm_client(settings)
        )
    except Exception:  # noqa: BLE001
        llm = MockLLMClient()

    configs: list[EvalConfig] = []
    for gate in ("off", "lexical"):
        g_lit: Literal["lexical", "off"] = gate  # type: ignore[assignment]
        configs.extend(
            [
                EvalConfig("Vector only (450t)", "vector", False, 450, g_lit),
                EvalConfig("BM25 only (450t)", "bm25", False, 450, g_lit),
                EvalConfig("Hybrid RRF (450t)", "hybrid", False, 450, g_lit),
                EvalConfig("Hybrid RRF (250t)", "hybrid", False, 250, g_lit),
            ]
        )

    results = [evaluate_config(c, records, tenders_dir, llm, settings) for c in configs]
    para_modes = evaluate_paraphrases(para_records, tenders_dir, llm, settings)

    sha, dirty = _git_state()
    json_path = Path("docs/eval_results.json")
    payload = write_eval_json(results, para_modes, json_path, commit_sha=sha, git_dirty=dirty)
    write_evaluation_report(payload, Path("docs/EVALUATION.md"))
    update_readme_eval_table(payload, Path("README.md"))

    print(f"Wrote {json_path}, docs/EVALUATION.md, and updated README.md (commit={sha})")
    for r in results:
        print(
            f"[{r.abstention_gate}] {r.config_name}: Hit@3={r.hit_at_3}% Hit@6={r.hit_at_6}% "
            f"Cit={r.citation_acc}% Ans={r.answer_acc}% Abs={r.abstention_acc}% p50={r.p50_ms}ms"
        )
    print("Paraphrases:", para_modes)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
