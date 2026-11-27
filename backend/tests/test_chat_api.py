"""Integration Tests for Conversational Research Agent API Endpoints."""

from unittest.mock import MagicMock
import pytest
from starlette.testclient import TestClient

from backend.app.agent.checkpoint import SqliteSaver
from backend.app.agent.memory import ConversationStore, get_conversation_store
from backend.app.agent.nodes import AgentNodes, get_agent_nodes
from backend.app.agent.tools import DocumentAgentTools, get_agent_tools
from backend.app.main import app
from backend.app.routes.chat import get_sqlite_saver
from backend.app.schemas.search import SearchResultItem
from backend.app.services.gemini_service import (
    GeminiNotConfiguredError,
    GeminiService,
    GeminiServiceError,
    get_gemini_service,
)
from backend.tests.test_document_processing import build_test_pdf_bytes

client = TestClient(app)


@pytest.fixture
def mock_chat_environment(tmp_path):
    """Provides isolated memory and mocked agent dependencies for API testing."""
    test_conv_db = tmp_path / "test_api_conv.db"
    test_chk_db = tmp_path / "test_api_chk.db"

    conv_store = ConversationStore(db_path=test_conv_db)
    saver = SqliteSaver(test_chk_db)

    mock_gemini = MagicMock(spec=GeminiService)
    mock_gemini.is_configured = True
    mock_gemini.default_model = "gemini-2.5-flash"
    mock_gemini.generate_text.return_value = {
        "success": True,
        "text": "The research highlights renewable energy efficiency gains [Doc: solar.pdf, Page 1].",
        "model": "gemini-2.5-flash",
    }

    mock_tools = MagicMock(spec=DocumentAgentTools)
    mock_tools.total_chunks_count.return_value = 5
    mock_tools.get_document_information.return_value = {
        "document_id": "doc-valid",
        "is_indexed": True,
        "indexed_chunks": 5,
        "filename": "solar.pdf",
    }
    mock_tools.search_documents.return_value = [
        SearchResultItem(
            chunk_id="chk-solar-1",
            document_id="doc-valid",
            filename="solar.pdf",
            page_number=1,
            chunk_index=0,
            text="Solar photovoltaic efficiency improved by 23% in 2024.",
            distance=0.12,
        )
    ]

    nodes = AgentNodes(gemini_service=mock_gemini, tools=mock_tools)

    app.dependency_overrides[get_conversation_store] = lambda: conv_store
    app.dependency_overrides[get_sqlite_saver] = lambda: saver
    app.dependency_overrides[get_agent_nodes] = lambda: nodes

    yield {
        "conv_store": conv_store,
        "saver": saver,
        "mock_gemini": mock_gemini,
        "mock_tools": mock_tools,
    }

    app.dependency_overrides.pop(get_conversation_store, None)
    app.dependency_overrides.pop(get_sqlite_saver, None)
    app.dependency_overrides.pop(get_agent_nodes, None)
    conv_store.close()
    saver.close()


def test_chat_empty_message_rejected():
    """Verify empty message is rejected with 422 Unprocessable Entity."""
    res = client.post("/api/v1/chat", json={"message": ""})
    assert res.status_code == 422


def test_chat_unindexed_document_returns_404(mock_chat_environment):
    """Verify targeting an unindexed document ID returns 404 Not Found."""
    env = mock_chat_environment
    env["mock_tools"].get_document_information.return_value = {
        "document_id": "doc-missing",
        "is_indexed": False,
    }

    res = client.post(
        "/api/v1/chat",
        json={"message": "What is in this document?", "document_id": "doc-missing"},
    )
    assert res.status_code == 404
    assert res.json()["detail"]["error"] == "DOCUMENT_NOT_INDEXED"


def test_chat_unconfigured_gemini_returns_503(mock_chat_environment):
    """Verify unconfigured Gemini key returns 503 Service Unavailable."""
    env = mock_chat_environment
    env["mock_gemini"].generate_text.side_effect = GeminiNotConfiguredError()

    res = client.post(
        "/api/v1/chat",
        json={"message": "Tell me about solar energy."},
    )
    assert res.status_code == 503
    assert res.json()["detail"]["error"] == "GEMINI_NOT_CONFIGURED"


def test_chat_quota_exceeded_returns_429(mock_chat_environment):
    """Verify Gemini quota error translates to HTTP 429."""
    env = mock_chat_environment
    env["mock_gemini"].generate_text.side_effect = GeminiServiceError(
        message="Gemini quota exceeded",
        status_code=429,
        error_code="QUOTA_EXCEEDED",
    )

    res = client.post(
        "/api/v1/chat",
        json={"message": "Explain solar panel dynamics."},
    )
    assert res.status_code == 429
    assert res.json()["detail"]["error"] == "QUOTA_EXCEEDED"


def test_chat_multi_turn_conversation_and_history(mock_chat_environment):
    """Verify full multi-turn conversation dialogue, history tracking, and deletion."""
    # Turn 1: Initial query
    res1 = client.post(
        "/api/v1/chat",
        json={"message": "What were the solar findings?", "document_id": "doc-valid"},
    )
    assert res1.status_code == 200
    data1 = res1.json()
    conv_id = data1["conversation_id"]
    assert conv_id is not None
    assert data1["workflow_status"] == "success"
    assert len(data1["source_citations"]) >= 1
    assert data1["source_citations"][0]["chunk_id"] == "chk-solar-1"
    assert data1["retrieved_chunks_summary"]["total_retrieved"] >= 1

    # Turn 2: Follow-up query in same conversation
    res2 = client.post(
        "/api/v1/chat",
        json={"message": "What about its efficiency rate?", "conversation_id": conv_id},
    )
    assert res2.status_code == 200
    data2 = res2.json()
    assert data2["conversation_id"] == conv_id

    # Retrieve history
    hist_res = client.get(f"/api/v1/chat/{conv_id}/history")
    assert hist_res.status_code == 200
    hist_data = hist_res.json()
    assert hist_data["conversation_id"] == conv_id
    assert hist_data["total_messages"] == 4  # (user, assistant, user, assistant)
    assert hist_data["messages"][0]["role"] == "user"
    assert hist_data["messages"][1]["role"] == "assistant"
    assert len(hist_data["messages"][1]["citations"]) >= 1

    # Delete conversation
    del_res = client.delete(f"/api/v1/chat/{conv_id}")
    assert del_res.status_code == 200
    assert del_res.json()["deleted"] is True

    # Subsequent delete returns 404
    del_again = client.delete(f"/api/v1/chat/{conv_id}")
    assert del_again.status_code == 404


def test_chat_e2e_pipeline_with_indexing():
    """Verify end-to-end PDF upload, indexing, and multi-turn agent conversation."""
    from backend.app.services.embedding_service import get_embedding_service, GeminiEmbeddingService

    mock_embed = MagicMock(spec=GeminiEmbeddingService)
    mock_embed.is_configured = True
    mock_embed.model_name = "gemini-embedding-2"
    mock_embed.output_dimension = 768
    mock_embed.embed_documents.return_value = [[0.5] * 768]
    mock_embed.embed_query.return_value = [0.5] * 768

    mock_gemini = MagicMock(spec=GeminiService)
    mock_gemini.is_configured = True
    mock_gemini.default_model = "gemini-2.5-flash"
    mock_gemini.generate_text.return_value = {
        "success": True,
        "text": "Geothermal systems harness subterranean heat [Page 1].",
        "model": "gemini-2.5-flash",
    }

    app.dependency_overrides[get_embedding_service] = lambda: mock_embed
    app.dependency_overrides[get_gemini_service] = lambda: mock_gemini

    try:
        # 1. Upload test PDF
        pdf_bytes = build_test_pdf_bytes(["Geothermal energy taps into volcanic reservoirs and subterranean heat."])
        up_res = client.post(
            "/api/v1/documents/upload",
            files={"file": ("geothermal.pdf", pdf_bytes, "application/pdf")},
        )
        assert up_res.status_code == 201
        doc_id = up_res.json()["document_id"]

        # 2. Index PDF
        idx_res = client.post(f"/api/v1/documents/{doc_id}/index")
        assert idx_res.status_code == 200

        # 3. Chat with agent
        chat_res = client.post(
            "/api/v1/chat",
            json={"message": "What is geothermal energy?", "document_id": doc_id},
        )
        assert chat_res.status_code == 200
        chat_data = chat_res.json()
        assert chat_data["workflow_status"] == "success"
        assert "subterranean heat" in chat_data["answer"]
        assert len(chat_data["source_citations"]) >= 1

        # Clean up
        client.delete(f"/api/v1/documents/{doc_id}/index")
        client.delete(f"/api/v1/chat/{chat_data['conversation_id']}")
    finally:
        app.dependency_overrides.pop(get_embedding_service, None)
        app.dependency_overrides.pop(get_gemini_service, None)
