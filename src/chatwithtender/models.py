"""Core Pydantic v2 data models for ChatWithTender."""

from datetime import UTC, datetime
from typing import Literal

from pydantic import BaseModel, Field


class PageContent(BaseModel):
    """Extracted text and markdown tables for a single PDF page."""

    page_number: int = Field(..., ge=1)
    text: str = ""
    tables: list[str] = Field(default_factory=list)
    used_ocr: bool = False


class Chunk(BaseModel):
    """A section-aware chunk with page and clause provenance."""

    doc_id: str
    chunk_id: str
    text: str
    embedded_text: str
    page_start: int = Field(..., ge=1)
    page_end: int = Field(..., ge=1)
    section_title: str = "General"
    clause_no: str | None = None
    is_table: bool = False
    source_file: str = ""


class DocumentMetadata(BaseModel):
    """Metadata for an indexed tender PDF."""

    doc_id: str
    filename: str
    file_hash: str
    pages: int = Field(..., ge=1)
    chunk_count: int = Field(..., ge=0)
    status: Literal["processing", "ready", "failed"] = "ready"
    created_at: datetime = Field(default_factory=lambda: datetime.now(UTC))


class Citation(BaseModel):
    """Page-level citation supporting an answer."""

    page: int = Field(..., ge=1)
    quote: str = Field(..., max_length=300)


class HistoryTurn(BaseModel):
    """Single conversation turn for follow-up question rewriting."""

    role: Literal["user", "assistant"]
    content: str = Field(..., min_length=1, max_length=4000)


class AskRequest(BaseModel):
    """Request body for asking a question about a tender document."""

    question: str = Field(..., min_length=1, max_length=1000)
    history: list[HistoryTurn] = Field(default_factory=list, max_length=20)
    enable_rerank: bool | None = None


class RetrievedChunk(BaseModel):
    """A retrieved chunk with its fusion/rerank score."""

    chunk: Chunk
    score: float


class AnswerResponse(BaseModel):
    """Grounded answer response with page citations and source chunks."""

    answer: str
    citations: list[Citation] = Field(default_factory=list)
    confidence: Literal["high", "medium", "low"] = "low"
    found: bool = False
    sources: list[RetrievedChunk] = Field(default_factory=list)
    latency_ms: float = 0.0
    rewritten_question: str | None = None


class ExtractedField(BaseModel):
    """Traceable extracted scalar/list field with page and evidence quote."""

    value: str | bool | int | float | list[str] | None = None
    page: int | None = Field(default=None, ge=1)
    evidence_quote: str | None = None


class EligibilityCriterion(BaseModel):
    """Single eligibility requirement extracted from the tender."""

    category: str
    requirement: str
    page: int | None = Field(default=None, ge=1)
    evidence_quote: str | None = None


class TenderSummary(BaseModel):
    """Structured summary of an Indian government tender."""

    doc_id: str
    tender_number: ExtractedField = Field(default_factory=ExtractedField)
    title: ExtractedField = Field(default_factory=ExtractedField)
    issuing_organisation: ExtractedField = Field(default_factory=ExtractedField)
    department: ExtractedField = Field(default_factory=ExtractedField)
    location: ExtractedField = Field(default_factory=ExtractedField)

    published_date: ExtractedField = Field(default_factory=ExtractedField)
    bid_submission_deadline: ExtractedField = Field(default_factory=ExtractedField)
    bid_opening_date: ExtractedField = Field(default_factory=ExtractedField)
    pre_bid_meeting_date: ExtractedField = Field(default_factory=ExtractedField)
    bid_validity_days: ExtractedField = Field(default_factory=ExtractedField)

    estimated_value: ExtractedField = Field(default_factory=ExtractedField)
    emd_amount: ExtractedField = Field(default_factory=ExtractedField)
    emd_exemption_for_msme: ExtractedField = Field(default_factory=ExtractedField)
    tender_fee: ExtractedField = Field(default_factory=ExtractedField)
    performance_security: ExtractedField = Field(default_factory=ExtractedField)

    eligibility: list[EligibilityCriterion] = Field(default_factory=list)
    documents_required: list[ExtractedField] = Field(default_factory=list)
    scope_of_work_summary: list[str] = Field(default_factory=list)
    technical_specifications_key_points: list[str] = Field(default_factory=list)
    evaluation_method: ExtractedField = Field(default_factory=ExtractedField)
    payment_terms: ExtractedField = Field(default_factory=ExtractedField)
    delivery_or_completion_period: ExtractedField = Field(default_factory=ExtractedField)
    penalties_and_liquidated_damages: ExtractedField = Field(default_factory=ExtractedField)
    warranty_or_amc: ExtractedField = Field(default_factory=ExtractedField)
    submission_mode: ExtractedField = Field(default_factory=ExtractedField)
    portal: ExtractedField = Field(default_factory=ExtractedField)
    contact_details: ExtractedField = Field(default_factory=ExtractedField)


class ChecklistItem(BaseModel):
    """Actionable bid preparation item."""

    task: str
    due_date: str | None = None
    page: int | None = Field(default=None, ge=1)


class ChecklistGroup(BaseModel):
    """Grouped bid checklist category."""

    category: Literal[
        "Before bidding",
        "Documents to prepare",
        "Financial",
        "Technical",
        "Submission",
    ]
    items: list[ChecklistItem] = Field(default_factory=list)


class BidChecklist(BaseModel):
    """Complete bid checklist for a tender."""

    doc_id: str
    groups: list[ChecklistGroup] = Field(default_factory=list)


class RiskFlag(BaseModel):
    """Potential risk or onerous clause detected in the tender."""

    severity: Literal["low", "medium", "high"]
    reason: str
    page: int | None = Field(default=None, ge=1)
    quote: str | None = None


class RiskReport(BaseModel):
    """Risk analysis report for a tender."""

    doc_id: str
    flags: list[RiskFlag] = Field(default_factory=list)
