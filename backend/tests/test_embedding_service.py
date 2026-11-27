"""Unit Tests for Gemini Embedding Service with Mocked GenAI Responses."""

from unittest.mock import MagicMock
import pytest
from google.genai import errors, types

from backend.app.config import Settings
from backend.app.services.embedding_service import (
    GeminiEmbeddingService,
    GeminiEmbeddingError,
)
from backend.app.services.gemini_service import GeminiNotConfiguredError


def make_mock_embedding_response(values_list):
    """Helper to construct a mock EmbedContentResponse."""
    embeddings = []
    for vals in values_list:
        content_emb = MagicMock()
        content_emb.values = vals
        embeddings.append(content_emb)
    response = MagicMock(spec=types.EmbedContentResponse)
    response.embeddings = embeddings
    return response


@pytest.fixture
def mock_settings():
    """Provides test settings with configured fake key."""
    return Settings(
        GEMINI_API_KEY="AIzaSyFakeTestKeyForUnitTests",
        GEMINI_EMBEDDING_MODEL="gemini-embedding-2",
        EMBEDDING_DIMENSION=768,
        EMBEDDING_BATCH_SIZE=2,
    )


def test_embedding_service_unconfigured():
    """Verify GeminiNotConfiguredError is raised when API key is missing."""
    empty_settings = Settings(GEMINI_API_KEY="")
    service = GeminiEmbeddingService(settings=empty_settings)
    with pytest.raises(GeminiNotConfiguredError):
        service.embed_query("test query")


def test_embed_query_successful(mock_settings):
    """Verify successful query embedding generation with task_type RETRIEVAL_QUERY."""
    mock_client = MagicMock()
    mock_vector = [0.1] * 768
    mock_client.models.embed_content.return_value = make_mock_embedding_response([mock_vector])

    service = GeminiEmbeddingService(settings=mock_settings, client=mock_client)
    result = service.embed_query("what is document intelligence?")

    assert len(result) == 768
    assert result[0] == 0.1
    # Verify call parameters
    mock_client.models.embed_content.assert_called_once()
    call_kwargs = mock_client.models.embed_content.call_args.kwargs
    assert call_kwargs["model"] == "gemini-embedding-2"
    assert call_kwargs["contents"] == "what is document intelligence?"
    assert call_kwargs["config"].task_type == "RETRIEVAL_QUERY"
    assert call_kwargs["config"].output_dimensionality == 768


def test_embed_documents_batching(mock_settings):
    """Verify embed_documents makes one API call per text and returns one vector per input.

    The Gemini embed_content API collapses a list of strings into a single
    embedding, so the service calls it once per text to guarantee a 1:1
    mapping between inputs and output vectors.

    With EMBEDDING_BATCH_SIZE=2 and 3 input texts the outer batch loop fires
    twice (batch [0,1] and batch [2]), but the inner per-text loop makes one
    call per text, so we expect exactly 3 API calls and 3 result vectors.
    """
    mock_client = MagicMock()
    # Three texts → three separate API calls, each returning one embedding
    vec1 = [0.1] * 768
    vec2 = [0.2] * 768
    vec3 = [0.3] * 768

    mock_client.models.embed_content.side_effect = [
        make_mock_embedding_response([vec1]),
        make_mock_embedding_response([vec2]),
        make_mock_embedding_response([vec3]),
    ]

    service = GeminiEmbeddingService(settings=mock_settings, client=mock_client)
    texts = ["Chunk one", "Chunk two", "Chunk three"]
    results = service.embed_documents(texts)

    assert len(results) == 3
    assert results[0][0] == 0.1
    assert results[1][0] == 0.2
    assert results[2][0] == 0.3
    # One API call per text (the API collapses a list to a single embedding)
    assert mock_client.models.embed_content.call_count == 3


def test_dimension_mismatch_raises_error(mock_settings):
    """Verify error is raised when model returns vector of unexpected dimension."""
    mock_client = MagicMock()
    # Return 512 dimensions instead of configured 768
    wrong_dim_vector = [0.1] * 512
    mock_client.models.embed_content.return_value = make_mock_embedding_response([wrong_dim_vector])

    service = GeminiEmbeddingService(settings=mock_settings, client=mock_client)
    with pytest.raises(GeminiEmbeddingError) as exc_info:
        service.embed_query("testing dimension check")

    assert exc_info.value.error_code == "DIMENSION_MISMATCH"
    assert "expected 768, got 512" in exc_info.value.message


def test_non_finite_embedding_value_raises_error(mock_settings):
    """Verify error is raised if embedding vector contains NaN or Infinity."""
    mock_client = MagicMock()
    nan_vector = [0.1] * 767 + [float("nan")]
    mock_client.models.embed_content.return_value = make_mock_embedding_response([nan_vector])

    service = GeminiEmbeddingService(settings=mock_settings, client=mock_client)
    with pytest.raises(GeminiEmbeddingError) as exc_info:
        service.embed_query("testing nan check")

    assert exc_info.value.error_code == "NON_FINITE_EMBEDDING"


def test_empty_query_raises_error(mock_settings):
    """Verify empty or blank query raises clean GeminiEmbeddingError."""
    service = GeminiEmbeddingService(settings=mock_settings)
    with pytest.raises(GeminiEmbeddingError) as exc_info:
        service.embed_query("   ")
    assert exc_info.value.error_code == "EMPTY_QUERY"


def test_quota_exceeded_error_handling(mock_settings):
    """Verify rate limit / quota 429 client errors map to QUOTA_EXCEEDED."""
    mock_client = MagicMock()
    client_err = errors.ClientError(429, {"error": {"message": "Resource has been exhausted (e.g. check quota)."}})
    mock_client.models.embed_content.side_effect = client_err

    service = GeminiEmbeddingService(settings=mock_settings, client=mock_client)
    with pytest.raises(GeminiEmbeddingError) as exc_info:
        service.embed_query("test query")

    assert exc_info.value.error_code == "QUOTA_EXCEEDED"
    assert exc_info.value.status_code == 429
