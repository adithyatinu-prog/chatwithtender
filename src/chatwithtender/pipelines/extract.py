"""Multi-pass structured extraction into TenderSummary with JSON caching."""

from pathlib import Path
from typing import Any

from chatwithtender.llm.base import LLMClient
from chatwithtender.llm.prompts import (
    EXTRACT_BASIC_PROMPT,
    EXTRACT_DATES_PROMPT,
    EXTRACT_ELIGIBILITY_DOCS_PROMPT,
    EXTRACT_FINANCIAL_PROMPT,
    EXTRACT_SCOPE_COMMERCIAL_PROMPT,
)
from chatwithtender.models import EligibilityCriterion, ExtractedField, TenderSummary
from chatwithtender.pipelines.qa import format_context
from chatwithtender.retrieval.hybrid import HybridRetriever


def _to_field(raw: Any) -> ExtractedField:
    if isinstance(raw, dict):
        return ExtractedField(
            value=raw.get("value"),
            page=raw.get("page") if isinstance(raw.get("page"), int) else None,
            evidence_quote=raw.get("evidence_quote"),
        )
    return ExtractedField()


def _run_pass(
    retriever: HybridRetriever,
    llm: LLMClient,
    query: str,
    prompt: str,
    top_k: int = 8,
) -> dict[str, Any]:
    hits = retriever.retrieve(query=query, top_k_retrieve=20, top_k_final=top_k)
    context_str, _ = format_context(hits)
    return llm.generate_json(
        system_prompt=prompt,
        user_prompt=context_str,
        max_tokens=900,
    )


def extract_tender_summary(
    doc_id: str,
    retriever: HybridRetriever,
    llm: LLMClient,
    cache_path: Path | None = None,
) -> TenderSummary:
    """Run focused multi-pass extraction and return validated TenderSummary."""
    if cache_path and cache_path.exists():
        return TenderSummary.model_validate_json(cache_path.read_text(encoding="utf-8"))

    basic = _run_pass(
        retriever,
        llm,
        "tender number title issuing organisation department location "
        "submission mode portal contact",
        EXTRACT_BASIC_PROMPT,
    )
    dates = _run_pass(
        retriever,
        llm,
        "published date bid submission deadline bid opening pre-bid meeting bid validity days",
        EXTRACT_DATES_PROMPT,
    )
    financial = _run_pass(
        retriever,
        llm,
        "estimated value EMD earnest money deposit MSME exemption tender fee performance security",
        EXTRACT_FINANCIAL_PROMPT,
    )
    elig_docs = _run_pass(
        retriever,
        llm,
        "eligibility criteria turnover experience similar work registrations documents required",
        EXTRACT_ELIGIBILITY_DOCS_PROMPT,
    )
    scope_comm = _run_pass(
        retriever,
        llm,
        "scope of work technical specifications evaluation L1 QCBS "
        "payment terms delivery penalty warranty",
        EXTRACT_SCOPE_COMMERCIAL_PROMPT,
    )

    eligibility = [
        EligibilityCriterion(
            category=str(item.get("category", "General")),
            requirement=str(item.get("requirement", "")),
            page=item.get("page") if isinstance(item.get("page"), int) else None,
            evidence_quote=item.get("evidence_quote"),
        )
        for item in (elig_docs.get("eligibility") or [])
        if isinstance(item, dict) and item.get("requirement")
    ]
    docs_required = [
        _to_field(item)
        for item in (elig_docs.get("documents_required") or [])
        if isinstance(item, dict) and item.get("value")
    ]

    summary = TenderSummary(
        doc_id=doc_id,
        tender_number=_to_field(basic.get("tender_number")),
        title=_to_field(basic.get("title")),
        issuing_organisation=_to_field(basic.get("issuing_organisation")),
        department=_to_field(basic.get("department")),
        location=_to_field(basic.get("location")),
        submission_mode=_to_field(basic.get("submission_mode")),
        portal=_to_field(basic.get("portal")),
        contact_details=_to_field(basic.get("contact_details")),
        published_date=_to_field(dates.get("published_date")),
        bid_submission_deadline=_to_field(dates.get("bid_submission_deadline")),
        bid_opening_date=_to_field(dates.get("bid_opening_date")),
        pre_bid_meeting_date=_to_field(dates.get("pre_bid_meeting_date")),
        bid_validity_days=_to_field(dates.get("bid_validity_days")),
        estimated_value=_to_field(financial.get("estimated_value")),
        emd_amount=_to_field(financial.get("emd_amount")),
        emd_exemption_for_msme=_to_field(financial.get("emd_exemption_for_msme")),
        tender_fee=_to_field(financial.get("tender_fee")),
        performance_security=_to_field(financial.get("performance_security")),
        eligibility=eligibility,
        documents_required=docs_required,
        scope_of_work_summary=[
            str(s) for s in (scope_comm.get("scope_of_work_summary") or []) if s
        ][:5],
        technical_specifications_key_points=[
            str(s) for s in (scope_comm.get("technical_specifications_key_points") or []) if s
        ],
        evaluation_method=_to_field(scope_comm.get("evaluation_method")),
        payment_terms=_to_field(scope_comm.get("payment_terms")),
        delivery_or_completion_period=_to_field(scope_comm.get("delivery_or_completion_period")),
        penalties_and_liquidated_damages=_to_field(
            scope_comm.get("penalties_and_liquidated_damages")
        ),
        warranty_or_amc=_to_field(scope_comm.get("warranty_or_amc")),
    )

    if cache_path:
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        cache_path.write_text(summary.model_dump_json(indent=2), encoding="utf-8")
    return summary
