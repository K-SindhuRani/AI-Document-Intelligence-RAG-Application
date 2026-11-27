"""Integration Tests for Semantic Search API."""

from unittest.mock import MagicMock
import pytest
from starlette.testclient import TestClient

from backend.app.main import app
from backend.app.services.embedding_service import get_embedding_service, GeminiEmbeddingService
from backend.tests.test_document_processing import build_test_pdf_bytes

client = TestClient(app)


@pytest.fixture
def mock_embedding_dependency():
    """Provides a mocked embedding service dependency generating deterministic 768-dim vectors."""
    mock_service = MagicMock(spec=GeminiEmbeddingService)
    mock_service.is_configured = True
    mock_service.model_name = "gemini-embedding-2"
    mock_service.output_dimension = 768

    def mock_embed_docs(texts):
        # Assign slight variations based on text content for testing similarity
        vectors = []
        for t in texts:
            if "biology" in t.lower():
                vectors.append([0.9] * 768)
            else:
                vectors.append([0.1] * 768)
        return vectors

    def mock_embed_q(q):
        if "biology" in q.lower():
            return [0.9] * 768
        return [0.1] * 768

    mock_service.embed_documents.side_effect = mock_embed_docs
    mock_service.embed_query.side_effect = mock_embed_q

    app.dependency_overrides[get_embedding_service] = lambda: mock_service
    yield mock_service
    app.dependency_overrides.pop(get_embedding_service, None)


def test_semantic_search_empty_query_rejected():
    """Verify empty query string is rejected with 422 Unprocessable Entity."""
    response = client.post("/api/v1/search", json={"query": ""})
    assert response.status_code == 422


def test_semantic_search_end_to_end(mock_embedding_dependency):
    """Verify uploading, indexing, and searching retrieves relevant chunks with metric distances."""
    # 1. Upload and index two distinct documents
    pdf1 = build_test_pdf_bytes(["Cellular biology explores mitochondria and genetic transcription."])
    pdf2 = build_test_pdf_bytes(["Microeconomics analyzes market supply and demand curves."])

    up1 = client.post("/api/v1/documents/upload", files={"file": ("bio.pdf", pdf1, "application/pdf")})
    up2 = client.post("/api/v1/documents/upload", files={"file": ("econ.pdf", pdf2, "application/pdf")})
    doc1_id = up1.json()["document_id"]
    doc2_id = up2.json()["document_id"]

    client.post(f"/api/v1/documents/{doc1_id}/index")
    client.post(f"/api/v1/documents/{doc2_id}/index")

    # 2. Search for biology query across all documents
    search_res = client.post(
        "/api/v1/search",
        json={"query": "What is cellular biology?", "top_k": 5},
    )
    assert search_res.status_code == 200
    data = search_res.json()
    assert data["query"] == "What is cellular biology?"
    assert data["total_results"] >= 1
    assert "metric_note" in data

    top_result = data["results"][0]
    assert "biology" in top_result["text"].lower()
    assert top_result["document_id"] == doc1_id
    assert isinstance(top_result["distance"], float)

    # 3. Search with document_id filter for doc2_id (economics)
    filtered_res = client.post(
        "/api/v1/search",
        json={
            "query": "market dynamics",
            "document_id": doc2_id,
            "top_k": 2,
        },
    )
    assert filtered_res.status_code == 200
    filtered_data = filtered_res.json()
    assert filtered_data["document_id_filter"] == doc2_id
    for item in filtered_data["results"]:
        assert item["document_id"] == doc2_id

    # Clean up test documents from index
    client.delete(f"/api/v1/documents/{doc1_id}/index")
    client.delete(f"/api/v1/documents/{doc2_id}/index")

