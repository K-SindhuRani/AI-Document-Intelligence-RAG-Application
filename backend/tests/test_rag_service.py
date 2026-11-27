"""Unit Tests for RAG Pipeline Service and Prompt Templates."""

from unittest.mock import MagicMock
import pytest

from backend.app.rag.prompt_templates import (
    RAG_SYSTEM_INSTRUCTION,
    format_context_sources,
    build_rag_prompt,
)
from backend.app.schemas.search import SearchResultItem
from backend.app.services.embedding_service import GeminiEmbeddingService
from backend.app.services.gemini_service import GeminiService, GeminiServiceError
from backend.app.services.rag_service import (
    RAGService,
    RAGServiceError,
    DocumentNotIndexedError,
)
from backend.app.services.vectorstore_service import VectorStoreService


def test_format_context_sources_empty():
    """Verify formatting empty context list returns fallback message."""
    result = format_context_sources([])
    assert "No relevant context excerpts available" in result


def test_format_context_sources_with_items():
    """Verify chunk formatting contains chunk index, page number, filename, and text."""
    chunks = [
        SearchResultItem(
            chunk_id="chunk-1",
            document_id="doc-123",
            filename="report.pdf",
            page_number=2,
            chunk_index=0,
            text="Quantum computing utilizes qubits for superposition.",
            distance=0.15,
        ),
        SearchResultItem(
            chunk_id="chunk-2",
            document_id="doc-123",
            filename="report.pdf",
            page_number=3,
            chunk_index=1,
            text="Decoherence presents the primary obstacle for scaling.",
            distance=0.25,
        ),
    ]
    formatted = format_context_sources(chunks)
    assert "SOURCE 1 [Document: report.pdf, Page: 2" in formatted
    assert "Quantum computing utilizes qubits" in formatted
    assert "SOURCE 2 [Document: report.pdf, Page: 3" in formatted
    assert "Decoherence presents" in formatted


def test_build_rag_prompt_structure():
    """Verify assembled prompt contains context, question, and citation guidelines."""
    chunks = [
        SearchResultItem(
            chunk_id="chunk-1",
            document_id="doc-123",
            filename="financials.pdf",
            page_number=1,
            chunk_index=0,
            text="Q3 revenue grew by 14% year-over-year.",
            distance=0.10,
        )
    ]
    prompt = build_rag_prompt(question="What was Q3 revenue growth?", chunks=chunks)
    assert "CONTEXT INFORMATION:" in prompt
    assert "financials.pdf" in prompt
    assert "Q3 revenue grew by 14%" in prompt
    assert "USER QUESTION: What was Q3 revenue growth?" in prompt
    assert "INSTRUCTIONS:" in prompt
    assert "[Page X]" in prompt


@pytest.mark.anyio
async def test_rag_service_empty_question_raises_error():
    """Verify that an empty or whitespace-only question raises RAGServiceError with 400."""
    rag_service = RAGService(
        gemini_service=MagicMock(spec=GeminiService),
        embedding_service=MagicMock(spec=GeminiEmbeddingService),
        vectorstore_service=MagicMock(spec=VectorStoreService),
    )
    with pytest.raises(RAGServiceError) as exc_info:
        await rag_service.answer_question(question="   ")
    assert exc_info.value.status_code == 400
    assert exc_info.value.error_code == "INVALID_QUESTION"


@pytest.mark.anyio
async def test_rag_service_unindexed_document_raises_404():
    """Verify that querying an unindexed document ID raises DocumentNotIndexedError (404)."""
    mock_vectorstore = MagicMock(spec=VectorStoreService)
    mock_vectorstore.get_document_index_status.return_value = {
        "document_id": "non-existent-id",
        "is_indexed": False,
        "indexed_chunks": 0,
    }

    rag_service = RAGService(
        gemini_service=MagicMock(spec=GeminiService),
        embedding_service=MagicMock(spec=GeminiEmbeddingService),
        vectorstore_service=mock_vectorstore,
    )

    with pytest.raises(DocumentNotIndexedError) as exc_info:
        await rag_service.answer_question(
            question="What is the summary?",
            document_id="non-existent-id",
        )
    assert exc_info.value.status_code == 404
    assert exc_info.value.error_code == "DOCUMENT_NOT_INDEXED"


@pytest.mark.anyio
async def test_rag_service_empty_vectorstore_returns_ungrounded():
    """Verify that when no chunks are in the vectorstore, a helpful message is returned."""
    mock_vectorstore = MagicMock(spec=VectorStoreService)
    mock_vectorstore.total_chunks_count.return_value = 0

    rag_service = RAGService(
        gemini_service=MagicMock(spec=GeminiService),
        embedding_service=MagicMock(spec=GeminiEmbeddingService),
        vectorstore_service=mock_vectorstore,
    )

    response = await rag_service.answer_question(question="How does photosynthesis work?")
    assert response.grounded is False
    assert response.total_sources == 0
    assert len(response.citations) == 0
    assert "No documents have been indexed yet" in response.answer


@pytest.mark.anyio
async def test_rag_service_no_matching_chunks_returns_insufficient_info():
    """Verify that if search returns no matching chunks, insufficient information is reported."""
    mock_embedding = MagicMock(spec=GeminiEmbeddingService)
    mock_embedding.embed_query.return_value = [0.1] * 768

    mock_vectorstore = MagicMock(spec=VectorStoreService)
    mock_vectorstore.total_chunks_count.return_value = 10
    mock_vectorstore.search_similar_chunks.return_value = []

    rag_service = RAGService(
        gemini_service=MagicMock(spec=GeminiService),
        embedding_service=mock_embedding,
        vectorstore_service=mock_vectorstore,
    )

    response = await rag_service.answer_question(question="What is the capital of Mars?")
    assert response.grounded is False
    assert response.total_sources == 0
    assert "do not contain sufficient information" in response.answer


@pytest.mark.anyio
async def test_rag_service_successful_grounded_answer():
    """Verify end-to-end grounded answer synthesis with proper citations and system prompt."""
    mock_embedding = MagicMock(spec=GeminiEmbeddingService)
    mock_embedding.embed_query.return_value = [0.2] * 768

    mock_vectorstore = MagicMock(spec=VectorStoreService)
    mock_vectorstore.total_chunks_count.return_value = 5
    mock_vectorstore.get_document_index_status.return_value = {
        "document_id": "doc-abc",
        "is_indexed": True,
        "indexed_chunks": 5,
    }
    mock_vectorstore.search_similar_chunks.return_value = [
        SearchResultItem(
            chunk_id="chunk-abc-1",
            document_id="doc-abc",
            filename="solar_system.pdf",
            page_number=4,
            chunk_index=2,
            text="Mars is the fourth planet from the Sun and the second-smallest planet in the Solar System.",
            distance=0.12,
        )
    ]

    mock_gemini = MagicMock(spec=GeminiService)
    mock_gemini.generate_text.return_value = {
        "success": True,
        "model": "gemini-2.5-flash",
        "text": "Mars is the fourth planet from the Sun [Doc: solar_system.pdf, Page 4].",
    }

    rag_service = RAGService(
        gemini_service=mock_gemini,
        embedding_service=mock_embedding,
        vectorstore_service=mock_vectorstore,
    )

    response = await rag_service.answer_question(
        question="What position is Mars from the Sun?",
        document_id="doc-abc",
        top_k=3,
        temperature=0.1,
    )

    assert response.grounded is True
    assert response.total_sources == 1
    assert len(response.citations) == 1
    assert "fourth planet" in response.answer
    assert response.model == "gemini-2.5-flash"
    assert response.document_id == "doc-abc"

    # Verify citation fields
    citation = response.citations[0]
    assert citation.page_number == 4
    assert citation.filename == "solar_system.pdf"
    assert citation.chunk_id == "chunk-abc-1"
    assert citation.distance == 0.12

    # Verify Gemini was called with system instruction and temperature
    mock_gemini.generate_text.assert_called_once()
    _, kwargs = mock_gemini.generate_text.call_args
    assert kwargs.get("system_instruction") == RAG_SYSTEM_INSTRUCTION
    assert kwargs.get("temperature") == 0.1


@pytest.mark.anyio
async def test_rag_service_gemini_error_propagation():
    """Verify that GeminiServiceError during generation propagates cleanly."""
    mock_embedding = MagicMock(spec=GeminiEmbeddingService)
    mock_embedding.embed_query.return_value = [0.1] * 768

    mock_vectorstore = MagicMock(spec=VectorStoreService)
    mock_vectorstore.total_chunks_count.return_value = 5
    mock_vectorstore.search_similar_chunks.return_value = [
        SearchResultItem(
            chunk_id="c1",
            document_id="d1",
            filename="test.pdf",
            page_number=1,
            chunk_index=0,
            text="Some test content.",
            distance=0.1,
        )
    ]

    mock_gemini = MagicMock(spec=GeminiService)
    mock_gemini.generate_text.side_effect = GeminiServiceError(
        message="Gemini quota exceeded",
        status_code=429,
        error_code="QUOTA_EXCEEDED",
    )

    rag_service = RAGService(
        gemini_service=mock_gemini,
        embedding_service=mock_embedding,
        vectorstore_service=mock_vectorstore,
    )

    with pytest.raises(GeminiServiceError) as exc_info:
        await rag_service.answer_question(question="What is the content?")
    assert exc_info.value.status_code == 429
    assert exc_info.value.error_code == "QUOTA_EXCEEDED"
