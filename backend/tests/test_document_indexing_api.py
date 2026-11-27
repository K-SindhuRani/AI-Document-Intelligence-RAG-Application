"""Integration Tests for Document Indexing & Management API Endpoints."""

from unittest.mock import MagicMock
import pytest
from starlette.testclient import TestClient

from backend.app.main import app
from backend.app.services.embedding_service import get_embedding_service, GeminiEmbeddingService
from backend.tests.test_document_processing import build_test_pdf_bytes

client = TestClient(app)


@pytest.fixture
def mock_embedding_dependency():
    """Provides a mocked embedding service dependency that generates 768-dim mock vectors."""
    mock_service = MagicMock(spec=GeminiEmbeddingService)
    mock_service.is_configured = True
    mock_service.model_name = "gemini-embedding-2"
    mock_service.output_dimension = 768

    def mock_embed_docs(texts):
        return [[0.05] * 768 for _ in texts]

    def mock_embed_q(q):
        return [0.05] * 768

    mock_service.embed_documents.side_effect = mock_embed_docs
    mock_service.embed_query.side_effect = mock_embed_q

    # Override FastAPI dependency
    app.dependency_overrides[get_embedding_service] = lambda: mock_service
    yield mock_service
    app.dependency_overrides.pop(get_embedding_service, None)


def test_index_missing_document_returns_404(mock_embedding_dependency):
    """Verify indexing a non-existent document ID returns 404 DOCUMENT_NOT_FOUND."""
    fake_id = "00000000-0000-0000-0000-000000000000"
    response = client.post(f"/api/v1/documents/{fake_id}/index")
    assert response.status_code == 404
    detail = response.json()["detail"]
    assert detail["error"] == "DOCUMENT_NOT_FOUND"


def test_full_upload_index_status_and_delete_lifecycle(mock_embedding_dependency):
    """Verify complete lifecycle: Upload PDF -> Index into ChromaDB -> Check Status -> Delete Index."""
    # 1. Upload a PDF first
    pdf_bytes = build_test_pdf_bytes([
        "Page 1: Artificial Intelligence in document comprehension.",
        "Page 2: Vector embeddings enable semantic similarity search.",
    ])
    upload_res = client.post(
        "/api/v1/documents/upload",
        files={"file": ("lifecycle_test.pdf", pdf_bytes, "application/pdf")},
    )
    assert upload_res.status_code == 201
    upload_data = upload_res.json()
    doc_id = upload_data["document_id"]

    # 2. Check initial index status (should not be indexed yet)
    status_res = client.get(f"/api/v1/documents/{doc_id}/index-status")
    assert status_res.status_code == 200
    assert status_res.json()["is_indexed"] is False

    # 3. Index the document into ChromaDB
    index_res = client.post(f"/api/v1/documents/{doc_id}/index")
    assert index_res.status_code == 200
    index_data = index_res.json()
    assert index_data["document_id"] == doc_id
    assert index_data["indexed_chunks"] == 2
    assert index_data["indexing_status"] == "indexed"
    assert index_data["embedding_dimensions"] == 768
    assert index_data["embedding_model"] == "gemini-embedding-2"
    assert "processing_time_seconds" in index_data

    # 4. Check index status after indexing (should be indexed)
    status_res2 = client.get(f"/api/v1/documents/{doc_id}/index-status")
    assert status_res2.status_code == 200
    status_data2 = status_res2.json()
    assert status_data2["is_indexed"] is True
    assert status_data2["indexed_chunks"] == 2

    # 5. Delete document vectors from ChromaDB
    delete_res = client.delete(f"/api/v1/documents/{doc_id}/index")
    assert delete_res.status_code == 200
    del_data = delete_res.json()
    assert del_data["status"] == "deleted"
    assert del_data["deleted_chunks"] == 2

    # 6. Verify status returns is_indexed: False again
    status_res3 = client.get(f"/api/v1/documents/{doc_id}/index-status")
    assert status_res3.status_code == 200
    assert status_res3.json()["is_indexed"] is False


def test_list_documents_and_get_chunks_endpoints(mock_embedding_dependency):
    """Verify GET /api/v1/documents and GET /api/v1/documents/{id}/chunks."""
    # Upload and index a document
    pdf_bytes = build_test_pdf_bytes(["Chunk test content for page inspection."])
    upload_res = client.post(
        "/api/v1/documents/upload",
        files={"file": ("chunks_inspection_test.pdf", pdf_bytes, "application/pdf")},
    )
    assert upload_res.status_code == 201
    doc_id = upload_res.json()["document_id"]

    # Index it
    index_res = client.post(f"/api/v1/documents/{doc_id}/index")
    assert index_res.status_code == 200

    # 1. Test list documents
    list_res = client.get("/api/v1/documents")
    assert list_res.status_code == 200
    docs = list_res.json()
    assert isinstance(docs, list)
    matching = [d for d in docs if d["document_id"] == doc_id]
    assert len(matching) == 1
    assert matching[0]["is_indexed"] is True
    assert matching[0]["indexed_chunks"] >= 1

    # 2. Test get chunks
    chunks_res = client.get(f"/api/v1/documents/{doc_id}/chunks")
    assert chunks_res.status_code == 200
    chunks = chunks_res.json()
    assert isinstance(chunks, list)
    assert len(chunks) >= 1
    assert "Chunk test content" in chunks[0]["text"]
    assert chunks[0]["page_number"] == 1

    # Cleanup index
    client.delete(f"/api/v1/documents/{doc_id}/index")


