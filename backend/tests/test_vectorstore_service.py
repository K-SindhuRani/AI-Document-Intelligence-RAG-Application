"""Unit Tests for ChromaDB Vector Store Service."""

import pytest
import chromadb

from backend.app.config import Settings
from backend.app.schemas.document import ChunkMetadata, DocumentChunk
from backend.app.services.vectorstore_service import VectorStoreService, VectorStoreError


@pytest.fixture
def temp_vectorstore(tmp_path):
    """Provides an isolated ChromaDB PersistentClient instance in a temporary folder."""
    settings = Settings(
        CHROMA_PERSIST_DIRECTORY=tmp_path / "test_vectorstore",
        CHROMA_COLLECTION_NAME="test_document_chunks",
        GEMINI_EMBEDDING_MODEL="gemini-embedding-2",
        EMBEDDING_DIMENSION=4,
    )
    # Using an ephemeral or isolated PersistentClient on tmp_path
    service = VectorStoreService(settings=settings)
    return service


def make_sample_chunk(document_id: str, index: int, text: str, page_num: int = 1) -> DocumentChunk:
    """Helper to synthesize a DocumentChunk."""
    return DocumentChunk(
        chunk_id=f"{document_id}_chunk_{index}",
        text=text,
        metadata=ChunkMetadata(
            document_id=document_id,
            original_filename="sample.pdf",
            page_number=page_num,
            chunk_index=index,
            total_chunks=1,
            char_count=len(text),
        ),
    )


def test_index_and_count_chunks(temp_vectorstore):
    """Verify chunks are stored and count increases accurately."""
    chunks = [
        make_sample_chunk("doc-1", 0, "First paragraph of document one."),
        make_sample_chunk("doc-1", 1, "Second paragraph of document one."),
    ]
    embeddings = [[0.1, 0.2, 0.3, 0.4], [0.2, 0.3, 0.4, 0.5]]

    indexed_count = temp_vectorstore.index_document_chunks("doc-1", chunks, embeddings)
    assert indexed_count == 2
    assert temp_vectorstore.total_chunks_count() == 2


def test_semantic_search_returns_ordered_results(temp_vectorstore):
    """Verify similarity search returns nearest vector and distance."""
    chunks = [
        make_sample_chunk("doc-1", 0, "Apples and oranges are delicious fruits."),
        make_sample_chunk("doc-1", 1, "Quantum computing uses superposition and qubits."),
    ]
    # Unit vectors for testing cosine distance
    embeddings = [
        [1.0, 0.0, 0.0, 0.0],  # "Apples"
        [0.0, 1.0, 0.0, 0.0],  # "Quantum"
    ]
    temp_vectorstore.index_document_chunks("doc-1", chunks, embeddings)

    # Search for vector identical to "Apples"
    query_vector = [1.0, 0.0, 0.0, 0.0]
    results = temp_vectorstore.search_similar_chunks(query_vector, top_k=2)

    assert len(results) == 2
    # Nearest match should be the apples chunk with distance ~ 0
    assert results[0].chunk_id == "doc-1_chunk_0"
    assert "Apples" in results[0].text
    assert results[0].distance < results[1].distance


def test_metadata_filter_by_document_id(temp_vectorstore):
    """Verify search respects document_id filter and isolates documents."""
    doc1_chunks = [make_sample_chunk("doc-A", 0, "Document A machine learning content.")]
    doc2_chunks = [make_sample_chunk("doc-B", 0, "Document B machine learning content.")]

    temp_vectorstore.index_document_chunks("doc-A", doc1_chunks, [[0.5, 0.5, 0.0, 0.0]])
    temp_vectorstore.index_document_chunks("doc-B", doc2_chunks, [[0.5, 0.5, 0.0, 0.0]])

    assert temp_vectorstore.total_chunks_count() == 2

    # Query with filter on doc-A only
    results = temp_vectorstore.search_similar_chunks(
        query_embedding=[0.5, 0.5, 0.0, 0.0],
        top_k=5,
        document_id="doc-A",
    )
    assert len(results) == 1
    assert results[0].document_id == "doc-A"


def test_controlled_reindexing_prevents_duplicates(temp_vectorstore):
    """Verify that re-indexing the same document replaces old records without duplicates."""
    chunks_v1 = [
        make_sample_chunk("doc-reindex", 0, "Old version chunk 0."),
        make_sample_chunk("doc-reindex", 1, "Old version chunk 1."),
    ]
    temp_vectorstore.index_document_chunks("doc-reindex", chunks_v1, [[0.1, 0.1, 0.1, 0.1], [0.2, 0.2, 0.2, 0.2]])
    assert temp_vectorstore.total_chunks_count() == 2

    # Re-index with new content (3 chunks)
    chunks_v2 = [
        make_sample_chunk("doc-reindex", 0, "New chunk 0."),
        make_sample_chunk("doc-reindex", 1, "New chunk 1."),
        make_sample_chunk("doc-reindex", 2, "New chunk 2."),
    ]
    temp_vectorstore.index_document_chunks("doc-reindex", chunks_v2, [[0.3, 0.3, 0.3, 0.3], [0.4, 0.4, 0.4, 0.4], [0.5, 0.5, 0.5, 0.5]])

    # Count must be exactly 3, not 5 (no duplicate accumulation)
    assert temp_vectorstore.total_chunks_count() == 3
    status = temp_vectorstore.get_document_index_status("doc-reindex")
    assert status["indexed_chunks"] == 3


def test_document_deletion_does_not_affect_other_docs(temp_vectorstore):
    """Verify deleting doc A leaves doc B chunks completely intact."""
    doc_a = [make_sample_chunk("doc-alpha", 0, "Alpha text.")]
    doc_b = [make_sample_chunk("doc-beta", 0, "Beta text.")]

    temp_vectorstore.index_document_chunks("doc-alpha", doc_a, [[0.1, 0.1, 0.1, 0.1]])
    temp_vectorstore.index_document_chunks("doc-beta", doc_b, [[0.2, 0.2, 0.2, 0.2]])
    assert temp_vectorstore.total_chunks_count() == 2

    deleted_count = temp_vectorstore.delete_document_vectors("doc-alpha")
    assert deleted_count == 1
    assert temp_vectorstore.total_chunks_count() == 1

    # Verify doc-beta is still present and searchable
    status_b = temp_vectorstore.get_document_index_status("doc-beta")
    assert status_b["is_indexed"] is True
    assert status_b["indexed_chunks"] == 1


def test_payload_mismatch_raises_error(temp_vectorstore):
    """Verify error raised when chunks and embeddings lists have unequal lengths."""
    chunks = [make_sample_chunk("doc-err", 0, "Text content")]
    embeddings = []  # Empty embeddings

    with pytest.raises(VectorStoreError) as exc_info:
        temp_vectorstore.index_document_chunks("doc-err", chunks, embeddings)
    assert exc_info.value.error_code == "INDEXING_PAYLOAD_MISMATCH"

