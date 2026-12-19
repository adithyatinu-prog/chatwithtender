"""API integration tests using FastAPI TestClient / httpx."""

from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from chatwithtender.api.deps import get_cached_settings, get_index_manager, get_llm, rate_limiter
from chatwithtender.api.main import create_app
from chatwithtender.config import Settings
from chatwithtender.llm.mock_client import MockLLMClient
from chatwithtender.retrieval.embeddings import HashEmbedder
from chatwithtender.retrieval.hybrid import DocumentIndexManager


@pytest.fixture()
def api_client(tmp_path: Path) -> TestClient:
    rate_limiter.reset()
    cfg = Settings(storage_dir=tmp_path / "storage", llm_provider="mock")
    manager = DocumentIndexManager(settings=cfg, embedder=HashEmbedder())
    llm = MockLLMClient()

    app = create_app()
    app.dependency_overrides[get_cached_settings] = lambda: cfg
    app.dependency_overrides[get_index_manager] = lambda: manager
    app.dependency_overrides[get_llm] = lambda: llm
    return TestClient(app)


def test_health_and_openapi(api_client: TestClient) -> None:
    resp = api_client.get("/health")
    assert resp.status_code == 200
    assert resp.json()["status"] == "ok"
    assert resp.headers["X-Content-Type-Options"] == "nosniff"

    docs = api_client.get("/openapi.json")
    assert docs.status_code == 200
    assert "/documents" in docs.json()["paths"]


def test_full_document_lifecycle(api_client: TestClient) -> None:
    pdf_bytes = Path("data/sample_tenders/gem_laptops_2026.pdf").read_bytes()
    up = api_client.post(
        "/documents",
        files={"file": ("gem_laptops_2026.pdf", pdf_bytes, "application/pdf")},
    )
    assert up.status_code == 201
    doc_id = up.json()["doc_id"]

    listed = api_client.get("/documents")
    assert listed.status_code == 200
    assert any(d["doc_id"] == doc_id for d in listed.json())

    meta = api_client.get(f"/documents/{doc_id}")
    assert meta.status_code == 200
    assert meta.json()["pages"] == 6

    ask = api_client.post(
        f"/documents/{doc_id}/ask",
        json={"question": "What is the EMD amount?"},
    )
    assert ask.status_code == 200
    assert ask.json()["found"] is True

    summary = api_client.get(f"/documents/{doc_id}/summary")
    assert summary.status_code == 200
    assert summary.json()["doc_id"] == doc_id

    checklist = api_client.get(f"/documents/{doc_id}/checklist")
    assert checklist.status_code == 200
    assert len(checklist.json()["groups"]) == 5

    risks = api_client.get(f"/documents/{doc_id}/risks")
    assert risks.status_code == 200

    exp_md = api_client.get(f"/documents/{doc_id}/export?format=md")
    assert exp_md.status_code == 200
    assert "Tender Analysis" in exp_md.text

    exp_json = api_client.get(f"/documents/{doc_id}/export?format=json")
    assert exp_json.status_code == 200
    assert exp_json.json()["summary"]["doc_id"] == doc_id

    deleted = api_client.delete(f"/documents/{doc_id}")
    assert deleted.status_code == 200
    assert api_client.get(f"/documents/{doc_id}").status_code == 404
