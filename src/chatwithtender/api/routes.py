"""API route handlers for document ingestion, QA, summary, checklist, risks, and export."""

import json
import tempfile
from pathlib import Path
from typing import Literal

from fastapi import (
    APIRouter,
    BackgroundTasks,
    Depends,
    File,
    HTTPException,
    Query,
    Response,
    UploadFile,
    status,
)

from chatwithtender import __version__
from chatwithtender.api.deps import (
    enforce_rate_limit,
    get_cached_settings,
    get_index_manager,
    get_llm,
    validate_doc_id,
    verify_api_key,
)
from chatwithtender.config import Settings
from chatwithtender.ingestion.pdf_loader import PDFIngestionError, validate_pdf_bytes
from chatwithtender.llm.base import LLMClient
from chatwithtender.models import (
    AnswerResponse,
    AskRequest,
    BidChecklist,
    DocumentMetadata,
    RiskReport,
    TenderSummary,
)
from chatwithtender.pipelines.checklist import generate_checklist
from chatwithtender.pipelines.extract import extract_tender_summary
from chatwithtender.pipelines.qa import ask_question
from chatwithtender.pipelines.risks import detect_risks
from chatwithtender.retrieval.hybrid import DocumentIndexManager

router = APIRouter()


def _precompute_analysis(
    doc_id: str,
    manager: DocumentIndexManager,
    llm: LLMClient,
) -> None:
    """Background task to precompute and cache summary, checklist, and risks."""
    try:
        doc_dir = manager.storage_dir / doc_id
        retriever = manager.get_retriever(doc_id)
        extract_tender_summary(
            doc_id, retriever=retriever, llm=llm, cache_path=doc_dir / "summary.json"
        )
        generate_checklist(
            doc_id, retriever=retriever, llm=llm, cache_path=doc_dir / "checklist.json"
        )
        detect_risks(doc_id, retriever=retriever, llm=llm, cache_path=doc_dir / "risks.json")
    except Exception:  # noqa: BLE001
        pass


@router.get("/health")
def health_check() -> dict[str, str]:
    """Liveness check endpoint."""
    return {"status": "ok", "version": __version__}


@router.post(
    "/documents",
    response_model=DocumentMetadata,
    status_code=status.HTTP_201_CREATED,
    dependencies=[Depends(verify_api_key), Depends(enforce_rate_limit)],
)
async def upload_document(
    background_tasks: BackgroundTasks,
    file: UploadFile = File(...),
    settings: Settings = Depends(get_cached_settings),
    manager: DocumentIndexManager = Depends(get_index_manager),
    llm: LLMClient = Depends(get_llm),
) -> DocumentMetadata:
    """Upload and index an Indian government tender PDF."""
    if file.content_type not in {"application/pdf", "application/x-pdf", None}:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Only application/pdf uploads are accepted.",
        )

    raw = await file.read()
    try:
        validate_pdf_bytes(raw, max_bytes=settings.max_upload_bytes)
    except PDFIngestionError as exc:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)) from exc

    safe_name = Path(file.filename or "tender.pdf").name
    with tempfile.NamedTemporaryFile(suffix=".pdf", delete=False) as tmp:
        tmp.write(raw)
        tmp_path = Path(tmp.name)

    try:
        meta = manager.index_pdf(tmp_path, original_filename=safe_name)
    except PDFIngestionError as exc:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)) from exc
    finally:
        tmp_path.unlink(missing_ok=True)

    background_tasks.add_task(_precompute_analysis, meta.doc_id, manager, llm)
    return meta


@router.get(
    "/documents",
    response_model=list[DocumentMetadata],
    dependencies=[Depends(verify_api_key), Depends(enforce_rate_limit)],
)
def list_documents(
    manager: DocumentIndexManager = Depends(get_index_manager),
) -> list[DocumentMetadata]:
    """List all indexed tender documents."""
    return manager.list_documents()


@router.get(
    "/documents/{doc_id}",
    response_model=DocumentMetadata,
    dependencies=[Depends(verify_api_key), Depends(enforce_rate_limit)],
)
def get_document(
    doc_id: str = Depends(validate_doc_id),
    manager: DocumentIndexManager = Depends(get_index_manager),
) -> DocumentMetadata:
    """Get metadata for a single document."""
    meta = manager.get_metadata(doc_id)
    if meta is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Document not found.")
    return meta


@router.delete(
    "/documents/{doc_id}",
    dependencies=[Depends(verify_api_key), Depends(enforce_rate_limit)],
)
def delete_document(
    doc_id: str = Depends(validate_doc_id),
    manager: DocumentIndexManager = Depends(get_index_manager),
) -> dict[str, bool]:
    """Delete a document's PDF, vector store, BM25 index, and cached files."""
    deleted = manager.delete_document(doc_id)
    if not deleted:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Document not found.")
    return {"deleted": True}


@router.post(
    "/documents/{doc_id}/ask",
    response_model=AnswerResponse,
    dependencies=[Depends(verify_api_key), Depends(enforce_rate_limit)],
)
def ask_document(
    payload: AskRequest,
    doc_id: str = Depends(validate_doc_id),
    settings: Settings = Depends(get_cached_settings),
    manager: DocumentIndexManager = Depends(get_index_manager),
    llm: LLMClient = Depends(get_llm),
) -> AnswerResponse:
    """Ask a grounded question about an indexed tender document."""
    if manager.get_metadata(doc_id) is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Document not found.")
    retriever = manager.get_retriever(doc_id)
    return ask_question(
        question=payload.question,
        retriever=retriever,
        llm=llm,
        history=payload.history,
        settings=settings,
        enable_rerank=payload.enable_rerank,
    )


@router.get(
    "/documents/{doc_id}/summary",
    response_model=TenderSummary,
    dependencies=[Depends(verify_api_key), Depends(enforce_rate_limit)],
)
def get_summary(
    doc_id: str = Depends(validate_doc_id),
    manager: DocumentIndexManager = Depends(get_index_manager),
    llm: LLMClient = Depends(get_llm),
) -> TenderSummary:
    """Return structured TenderSummary (cached on disk)."""
    if manager.get_metadata(doc_id) is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Document not found.")
    retriever = manager.get_retriever(doc_id)
    cache_path = manager.storage_dir / doc_id / "summary.json"
    return extract_tender_summary(doc_id, retriever=retriever, llm=llm, cache_path=cache_path)


@router.get(
    "/documents/{doc_id}/checklist",
    response_model=BidChecklist,
    dependencies=[Depends(verify_api_key), Depends(enforce_rate_limit)],
)
def get_checklist(
    doc_id: str = Depends(validate_doc_id),
    manager: DocumentIndexManager = Depends(get_index_manager),
    llm: LLMClient = Depends(get_llm),
) -> BidChecklist:
    """Return grouped BidChecklist (cached on disk)."""
    if manager.get_metadata(doc_id) is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Document not found.")
    retriever = manager.get_retriever(doc_id)
    cache_path = manager.storage_dir / doc_id / "checklist.json"
    return generate_checklist(doc_id, retriever=retriever, llm=llm, cache_path=cache_path)


@router.get(
    "/documents/{doc_id}/risks",
    response_model=RiskReport,
    dependencies=[Depends(verify_api_key), Depends(enforce_rate_limit)],
)
def get_risks(
    doc_id: str = Depends(validate_doc_id),
    manager: DocumentIndexManager = Depends(get_index_manager),
    llm: LLMClient = Depends(get_llm),
) -> RiskReport:
    """Return RiskReport (cached on disk)."""
    if manager.get_metadata(doc_id) is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Document not found.")
    retriever = manager.get_retriever(doc_id)
    cache_path = manager.storage_dir / doc_id / "risks.json"
    return detect_risks(doc_id, retriever=retriever, llm=llm, cache_path=cache_path)


def _summary_to_markdown(
    meta: DocumentMetadata,
    summary: TenderSummary,
    checklist: BidChecklist,
    risks: RiskReport,
) -> str:
    lines = [
        f"# Tender Analysis: {meta.filename}",
        "",
        f"- **Document ID:** `{meta.doc_id}`",
        f"- **Pages:** {meta.pages}",
        f"- **Tender Number:** {summary.tender_number.value or 'N/A'} "
        f"(p.{summary.tender_number.page or '-'})",
        f"- **Title:** {summary.title.value or 'N/A'}",
        f"- **Estimated Value:** {summary.estimated_value.value or 'N/A'}",
        f"- **EMD:** {summary.emd_amount.value or 'N/A'}",
        f"- **Submission Deadline:** {summary.bid_submission_deadline.value or 'N/A'}",
        "",
        "## Bid Checklist",
    ]
    for grp in checklist.groups:
        lines.append(f"### {grp.category}")
        for it in grp.items:
            lines.append(f"- [ ] {it.task} (p.{it.page or '-'})")
    lines.extend(["", "## Risk Flags"])
    if not risks.flags:
        lines.append("- No major risks flagged.")
    else:
        for flag in risks.flags:
            lines.append(f"- **[{flag.severity.upper()}]** {flag.reason} (p.{flag.page or '-'})")
    return "\n".join(lines)


@router.get(
    "/documents/{doc_id}/export",
    dependencies=[Depends(verify_api_key), Depends(enforce_rate_limit)],
)
def export_report(
    doc_id: str = Depends(validate_doc_id),
    format: Literal["md", "json"] = Query(default="md"),
    manager: DocumentIndexManager = Depends(get_index_manager),
    llm: LLMClient = Depends(get_llm),
) -> Response:
    """Export summary, checklist, and risks as downloadable Markdown or JSON."""
    meta = manager.get_metadata(doc_id)
    if meta is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Document not found.")

    retriever = manager.get_retriever(doc_id)
    doc_dir = manager.storage_dir / doc_id
    summary = extract_tender_summary(
        doc_id, retriever=retriever, llm=llm, cache_path=doc_dir / "summary.json"
    )
    checklist = generate_checklist(
        doc_id, retriever=retriever, llm=llm, cache_path=doc_dir / "checklist.json"
    )
    risks = detect_risks(doc_id, retriever=retriever, llm=llm, cache_path=doc_dir / "risks.json")

    if format == "json":
        payload = {
            "document": meta.model_dump(mode="json"),
            "summary": summary.model_dump(mode="json"),
            "checklist": checklist.model_dump(mode="json"),
            "risks": risks.model_dump(mode="json"),
        }
        return Response(
            content=json.dumps(payload, indent=2),
            media_type="application/json",
            headers={"Content-Disposition": f'attachment; filename="tender_{doc_id}.json"'},
        )

    md = _summary_to_markdown(meta, summary, checklist, risks)
    return Response(
        content=md,
        media_type="text/markdown",
        headers={"Content-Disposition": f'attachment; filename="tender_{doc_id}.md"'},
    )
