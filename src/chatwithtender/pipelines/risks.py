"""Risk flag detector for onerous or restrictive tender clauses."""

from pathlib import Path
from typing import Literal, cast

from chatwithtender.llm.base import LLMClient
from chatwithtender.llm.prompts import RISK_DETECTION_PROMPT
from chatwithtender.models import RiskFlag, RiskReport
from chatwithtender.pipelines.qa import format_context
from chatwithtender.retrieval.hybrid import HybridRetriever

Severity = Literal["low", "medium", "high"]


def detect_risks(
    doc_id: str,
    retriever: HybridRetriever,
    llm: LLMClient,
    cache_path: Path | None = None,
) -> RiskReport:
    """Detect bidder risk flags in a tender document."""
    if cache_path and cache_path.exists():
        return RiskReport.model_validate_json(cache_path.read_text(encoding="utf-8"))

    hits = retriever.retrieve(
        query=(
            "deadline EMD turnover penalty liquidated damages payment terms "
            "brand termination price variation site visit"
        ),
        top_k_retrieve=20,
        top_k_final=10,
    )
    context_str, _ = format_context(hits)
    raw = llm.generate_json(
        system_prompt=RISK_DETECTION_PROMPT,
        user_prompt=context_str,
        max_tokens=900,
    )

    flags: list[RiskFlag] = []
    for item in raw.get("flags") or []:
        if not isinstance(item, dict) or not item.get("reason"):
            continue
        sev = str(item.get("severity", "medium")).lower()
        if sev not in {"low", "medium", "high"}:
            sev = "medium"
        flags.append(
            RiskFlag(
                severity=cast(Severity, sev),
                reason=str(item["reason"]),
                page=item.get("page") if isinstance(item.get("page"), int) else None,
                quote=item.get("quote"),
            )
        )

    report = RiskReport(doc_id=doc_id, flags=flags)
    if cache_path:
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        cache_path.write_text(report.model_dump_json(indent=2), encoding="utf-8")
    return report
