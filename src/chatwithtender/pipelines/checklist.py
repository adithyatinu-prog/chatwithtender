"""Bid preparation checklist generator with JSON caching."""

from pathlib import Path
from typing import Literal, cast

from chatwithtender.llm.base import LLMClient
from chatwithtender.llm.prompts import CHECKLIST_PROMPT
from chatwithtender.models import BidChecklist, ChecklistGroup, ChecklistItem
from chatwithtender.pipelines.qa import format_context
from chatwithtender.retrieval.hybrid import HybridRetriever

ChecklistCategory = Literal[
    "Before bidding",
    "Documents to prepare",
    "Financial",
    "Technical",
    "Submission",
]

_VALID_CATEGORIES: set[str] = {
    "Before bidding",
    "Documents to prepare",
    "Financial",
    "Technical",
    "Submission",
}


def generate_checklist(
    doc_id: str,
    retriever: HybridRetriever,
    llm: LLMClient,
    cache_path: Path | None = None,
) -> BidChecklist:
    """Generate a grouped bid checklist for a tender document."""
    if cache_path and cache_path.exists():
        return BidChecklist.model_validate_json(cache_path.read_text(encoding="utf-8"))

    hits = retriever.retrieve(
        query="eligibility documents required EMD tender fee technical specs submission deadline",
        top_k_retrieve=20,
        top_k_final=10,
    )
    context_str, _ = format_context(hits)
    raw = llm.generate_json(
        system_prompt=CHECKLIST_PROMPT,
        user_prompt=context_str,
        max_tokens=900,
    )

    groups: list[ChecklistGroup] = []
    for grp in raw.get("groups") or []:
        if not isinstance(grp, dict):
            continue
        cat = str(grp.get("category", ""))
        if cat not in _VALID_CATEGORIES:
            continue
        items = [
            ChecklistItem(
                task=str(it.get("task", "")),
                due_date=it.get("due_date"),
                page=it.get("page") if isinstance(it.get("page"), int) else None,
            )
            for it in (grp.get("items") or [])
            if isinstance(it, dict) and it.get("task")
        ]
        groups.append(ChecklistGroup(category=cast(ChecklistCategory, cat), items=items))

    checklist = BidChecklist(doc_id=doc_id, groups=groups)
    if cache_path:
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        cache_path.write_text(checklist.model_dump_json(indent=2), encoding="utf-8")
    return checklist
