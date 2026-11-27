"""Integration Tests for RAG Question Answering API."""

from unittest.mock import MagicMock
import pytest
from starlette.testclient import TestClient

from backend.app.main import app
from backend.app.schemas.rag import CitationItem, RAGQueryResponse
from backend.app.services.gemini_service import GeminiNotConfiguredError, GeminiServiceError
from backend.app.services.rag_service import (
    DocumentNotIndexedError,
    RAGService,
    get_rag_service,
)

client = TestClient(app)


@pytest.fixture
def mock_rag_service():
    """Provides a mocked RAGService dependency."""
    mock = MagicMock(spec=RAGService)
    app.dependency_overrides[get_rag_service] = lambda: mock
    yield mock
    app.dependency_overrides.pop(get_rag_service, None)


def test_api_rag_ask_empty_question_rejected():
    """Verify that empty question fails Pydantic schema validation with 422."""
    res = client.post("/api/v1/rag/ask", json={"question": ""})
    assert res.status_code == 422


def test_api_rag_ask_successful(mock_rag_service):
    """Verify POST /api/v1/rag/ask successfully returns grounded answer and citations."""
    mock_rag_service.answer_question.return_value = RAGQueryResponse(
        question="What is the main finding?",
        answer="The study finds significant performance improvements [Doc: study.pdf, Page 2].",
        document_id=None,
        model="gemini-2.5-flash",
        grounded=True,
        total_sources=1,
        citations=[
            CitationItem(
                chunk_id="chunk-1",
                document_id="doc-1",
                filename="study.pdf",
                page_number=2,
                chunk_index=0,
                snippet="Performance improved by 45%...",
                distance=0.15,
            )
        ],
        processing_time_seconds=0.45,
    )

    response = client.post(
        "/api/v1/rag/ask",
        json={"question": "What is the main finding?", "top_k": 3},
    )

    assert response.status_code == 200
    data = response.json()
    assert data["question"] == "What is the main finding?"
    assert data["grounded"] is True
    assert data["total_sources"] == 1
    assert len(data["citations"]) == 1
    assert data["citations"][0]["page_number"] == 2
    assert "study.pdf" in data["citations"][0]["filename"]


def test_api_rag_ask_unconfigured_gemini_503(mock_rag_service):
    """Verify that unconfigured Gemini raises 503 Service Unavailable."""
    mock_rag_service.answer_question.side_effect = GeminiNotConfiguredError()

    response = client.post(
        "/api/v1/rag/ask",
        json={"question": "Test question with unconfigured Gemini"},
    )
    assert response.status_code == 503
    assert response.json()["detail"]["error"] == "GEMINI_NOT_CONFIGURED"


def test_api_rag_ask_quota_exceeded_429(mock_rag_service):
    """Verify that Gemini quota errors return 429 Too Many Requests."""
    mock_rag_service.answer_question.side_effect = GeminiServiceError(
        message="Gemini quota exceeded",
        status_code=429,
        error_code="QUOTA_EXCEEDED",
    )

    response = client.post(
        "/api/v1/rag/ask",
        json={"question": "Test question that exceeds quota"},
    )
    assert response.status_code == 429
    assert response.json()["detail"]["error"] == "QUOTA_EXCEEDED"


def test_api_document_ask_successful(mock_rag_service):
    """Verify POST /api/v1/documents/{document_id}/ask routes correctly."""
    mock_rag_service.answer_question.return_value = RAGQueryResponse(
        question="What is section 3 about?",
        answer="Section 3 details the architecture [Page 5].",
        document_id="doc-xyz-123",
        model="gemini-2.5-flash",
        grounded=True,
        total_sources=1,
        citations=[
            CitationItem(
                chunk_id="chunk-3",
                document_id="doc-xyz-123",
                filename="arch.pdf",
                page_number=5,
                chunk_index=2,
                snippet="Architecture section content...",
                distance=0.08,
            )
        ],
        processing_time_seconds=0.32,
    )

    response = client.post(
        "/api/v1/documents/doc-xyz-123/ask",
        json={"question": "What is section 3 about?"},
    )

    assert response.status_code == 200
    data = response.json()
    assert data["document_id"] == "doc-xyz-123"
    assert data["grounded"] is True
    assert len(data["citations"]) == 1


def test_api_document_ask_unindexed_document_404(mock_rag_service):
    """Verify querying an unindexed document ID returns 404 Not Found."""
    mock_rag_service.answer_question.side_effect = DocumentNotIndexedError("doc-not-indexed")

    response = client.post(
        "/api/v1/documents/doc-not-indexed/ask",
        json={"question": "Explain this unindexed document"},
    )
    assert response.status_code == 404
    assert response.json()["detail"]["error"] == "DOCUMENT_NOT_INDEXED"


def test_api_rag_e2e_pipeline():
    """Verify end-to-end PDF upload, indexing, and grounded RAG answer synthesis."""
    from backend.app.services.embedding_service import get_embedding_service, GeminiEmbeddingService
    from backend.app.services.gemini_service import get_gemini_service, GeminiService
    from backend.tests.test_document_processing import build_test_pdf_bytes

    # Setup mocked embedding service
    mock_embed = MagicMock(spec=GeminiEmbeddingService)
    mock_embed.is_configured = True
    mock_embed.model_name = "gemini-embedding-2"
    mock_embed.output_dimension = 768
    mock_embed.embed_documents.return_value = [[0.8] * 768]
    mock_embed.embed_query.return_value = [0.8] * 768

    # Setup mocked Gemini service for generation
    mock_gemini = MagicMock(spec=GeminiService)
    mock_gemini.is_configured = True
    mock_gemini.default_model = "gemini-2.5-flash"
    mock_gemini.generate_text.return_value = {
        "success": True,
        "model": "gemini-2.5-flash",
        "text": "AI in medicine enables automated radiology screening and genomics analysis [Page 1].",
    }

    app.dependency_overrides[get_embedding_service] = lambda: mock_embed
    app.dependency_overrides[get_gemini_service] = lambda: mock_gemini

    try:
        # 1. Upload PDF
        pdf_bytes = build_test_pdf_bytes([
            "Artificial Intelligence in medicine enables automated radiology screening and genomics analysis."
        ])
        up_res = client.post(
            "/api/v1/documents/upload",
            files={"file": ("medicine_ai.pdf", pdf_bytes, "application/pdf")},
        )
        assert up_res.status_code == 201
        doc_id = up_res.json()["document_id"]

        # 2. Index PDF
        idx_res = client.post(f"/api/v1/documents/{doc_id}/index")
        assert idx_res.status_code == 200

        # 3. Global RAG query
        rag_res = client.post(
            "/api/v1/rag/ask",
            json={"question": "How is AI applied in medicine?", "top_k": 3},
        )
        assert rag_res.status_code == 200
        rag_data = rag_res.json()
        assert rag_data["grounded"] is True
        assert rag_data["total_sources"] >= 1
        assert "radiology screening" in rag_data["answer"]
        assert rag_data["citations"][0]["document_id"] == doc_id
        assert rag_data["citations"][0]["page_number"] == 1

        # 4. Scoped document query
        doc_rag_res = client.post(
            f"/api/v1/documents/{doc_id}/ask",
            json={"question": "What does genomics analysis do?"},
        )
        assert doc_rag_res.status_code == 200
        doc_rag_data = doc_rag_res.json()
        assert doc_rag_data["document_id"] == doc_id
        assert doc_rag_data["grounded"] is True

        # Clean up
        client.delete(f"/api/v1/documents/{doc_id}/index")
    finally:
        app.dependency_overrides.pop(get_embedding_service, None)
        app.dependency_overrides.pop(get_gemini_service, None)

