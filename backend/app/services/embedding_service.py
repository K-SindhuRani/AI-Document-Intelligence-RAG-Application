"""Gemini Embedding Service.

Integrates with Google Gen AI SDK to generate dense vector embeddings
using official Gemini Embedding models (e.g. 'gemini-embedding-2').
Handles batching, task-type conditioning, dimension validation, and robust error handling.
NEVER exposes or logs raw API keys or sensitive document content.
"""

import logging
import math
from typing import List, Optional
from google import genai
from google.genai import errors, types

from backend.app.config import get_settings, Settings
from backend.app.services.gemini_service import GeminiNotConfiguredError

logger = logging.getLogger(__name__)


class GeminiEmbeddingError(Exception):
    """Base exception for Gemini embedding generation errors."""

    def __init__(self, message: str, error_code: str = "EMBEDDING_ERROR", status_code: int = 500):
        super().__init__(message)
        self.message = message
        self.error_code = error_code
        self.status_code = status_code


class GeminiEmbeddingService:
    """Service wrapping Google GenAI SDK embedding capabilities."""

    def __init__(self, settings: Optional[Settings] = None, client: Optional[genai.Client] = None):
        self.settings = settings or get_settings()
        self._client = client

    @property
    def is_configured(self) -> bool:
        """Check if a valid Gemini API key is configured."""
        return self.settings.is_gemini_configured

    @property
    def model_name(self) -> str:
        """Configured Gemini embedding model ID."""
        return self.settings.gemini_embedding_model

    @property
    def output_dimension(self) -> int:
        """Configured vector dimension (e.g., 768)."""
        return self.settings.embedding_dimension

    def _get_client(self) -> genai.Client:
        """Obtain or initialize the GenAI client instance."""
        if not self.is_configured:
            raise GeminiNotConfiguredError()
        if self._client is None:
            self._client = genai.Client(api_key=self.settings.gemini_api_key)
        return self._client

    def _validate_vector(self, vector: List[float], expected_dim: int, item_index: int) -> None:
        """Ensure vector contains valid finite numerical values and matches expected dimension."""
        if not vector or not isinstance(vector, list):
            raise GeminiEmbeddingError(
                message=f"Received empty or invalid vector structure at index {item_index}.",
                error_code="INVALID_EMBEDDING_FORMAT",
                status_code=502,
            )
        if len(vector) != expected_dim:
            raise GeminiEmbeddingError(
                message=(
                    f"Vector dimension mismatch at index {item_index}: expected {expected_dim}, "
                    f"got {len(vector)} from model '{self.model_name}'."
                ),
                error_code="DIMENSION_MISMATCH",
                status_code=502,
            )
        for val in vector:
            if not isinstance(val, (int, float)) or math.isnan(val) or math.isinf(val):
                raise GeminiEmbeddingError(
                    message=f"Non-finite or invalid numerical value in embedding vector at index {item_index}.",
                    error_code="NON_FINITE_EMBEDDING",
                    status_code=502,
                )

    def embed_documents(self, texts: List[str]) -> List[List[float]]:
        """Generate embeddings for a list of document chunks using batching.

        Applies task_type='RETRIEVAL_DOCUMENT' as recommended for indexing chunks in RAG.

        Args:
            texts: List of text strings to embed.

        Returns:
            List of float vectors, each of length `output_dimension`.

        Raises:
            GeminiNotConfiguredError: If API key is missing.
            GeminiEmbeddingError: If API, network, or dimension validation errors occur.
        """
        if not texts:
            return []

        client = self._get_client()
        batch_size = max(1, self.settings.embedding_batch_size)
        all_embeddings: List[List[float]] = []

        config = types.EmbedContentConfig(
            task_type="RETRIEVAL_DOCUMENT",
            output_dimensionality=self.output_dimension,
        )

        for batch_start in range(0, len(texts), batch_size):
            batch_texts = texts[batch_start : batch_start + batch_size]

            # NOTE: The Gemini embed_content API collapses a list of strings into a
            # single embedding when `contents` is a list. We must call it once per
            # text to get one embedding per document chunk.
            for local_idx, raw_text in enumerate(batch_texts):
                sanitized = raw_text if raw_text.strip() else " "
                global_idx = batch_start + local_idx

                try:
                    response = client.models.embed_content(
                        model=self.model_name,
                        contents=sanitized,
                        config=config,
                    )
                except errors.ClientError as exc:
                    code = getattr(exc, "code", 400)
                    msg = str(exc)
                    if "quota" in msg.lower() or code == 429:
                        raise GeminiEmbeddingError("Gemini embedding quota exceeded or rate limited.", error_code="QUOTA_EXCEEDED", status_code=429)
                    if "key" in msg.lower() or code in (401, 403):
                        raise GeminiEmbeddingError("Invalid Gemini API key or unauthorized access.", error_code="UNAUTHORIZED", status_code=401)
                    raise GeminiEmbeddingError(f"Gemini embedding client error: {msg}", error_code="CLIENT_ERROR", status_code=code)
                except errors.ServerError as exc:
                    raise GeminiEmbeddingError("Gemini embedding service temporarily unavailable (Server error).", error_code="SERVER_ERROR", status_code=503)
                except errors.APIError as exc:
                    raise GeminiEmbeddingError(f"Gemini API error during embedding: {str(exc)}", error_code="API_ERROR", status_code=500)
                except Exception as exc:
                    raise GeminiEmbeddingError(f"Connection failure communicating with Gemini embedding service: {str(exc)}", error_code="NETWORK_ERROR", status_code=500)

                if not response or not response.embeddings:
                    raise GeminiEmbeddingError(
                        f"No embedding returned for chunk at index {global_idx}.",
                        error_code="EMPTY_API_RESPONSE",
                        status_code=502,
                    )

                values = response.embeddings[0].values or []
                self._validate_vector(values, self.output_dimension, global_idx)
                all_embeddings.append(values)
                logger.debug("Embedded chunk %d/%d (dim=%d)", global_idx + 1, len(texts), len(values))

        return all_embeddings

    def embed_query(self, query: str) -> List[float]:
        """Generate embedding for a single user query.

        Applies task_type='RETRIEVAL_QUERY' for optimal semantic search alignment.

        Args:
            query: Natural language query string.

        Returns:
            Float vector of length `output_dimension`.

        Raises:
            GeminiNotConfiguredError: If API key is missing.
            GeminiEmbeddingError: If input is empty, API fails, or dimensions mismatch.
        """
        if not query or not query.strip():
            raise GeminiEmbeddingError("Search query cannot be empty.", error_code="EMPTY_QUERY", status_code=400)

        client = self._get_client()

        config = types.EmbedContentConfig(
            task_type="RETRIEVAL_QUERY",
            output_dimensionality=self.output_dimension,
        )

        try:
            response = client.models.embed_content(
                model=self.model_name,
                contents=query.strip(),
                config=config,
            )
        except errors.ClientError as exc:
            code = getattr(exc, "code", 400)
            msg = str(exc)
            if "quota" in msg.lower() or code == 429:
                raise GeminiEmbeddingError("Gemini embedding quota exceeded or rate limited.", error_code="QUOTA_EXCEEDED", status_code=429)
            if "key" in msg.lower() or code in (401, 403):
                raise GeminiEmbeddingError("Invalid Gemini API key or unauthorized access.", error_code="UNAUTHORIZED", status_code=401)
            raise GeminiEmbeddingError(f"Gemini query embedding client error: {msg}", error_code="CLIENT_ERROR", status_code=code)
        except errors.ServerError as exc:
            raise GeminiEmbeddingError("Gemini embedding service temporarily unavailable.", error_code="SERVER_ERROR", status_code=503)
        except errors.APIError as exc:
            raise GeminiEmbeddingError(f"Gemini API error during query embedding: {str(exc)}", error_code="API_ERROR", status_code=500)
        except Exception as exc:
            raise GeminiEmbeddingError(f"Connection error generating query embedding: {str(exc)}", error_code="NETWORK_ERROR", status_code=500)

        if not response or not response.embeddings or len(response.embeddings) == 0:
            raise GeminiEmbeddingError("No embedding returned for query.", error_code="EMPTY_API_RESPONSE", status_code=502)

        vector = response.embeddings[0].values or []
        self._validate_vector(vector, self.output_dimension, 0)
        return vector


def get_embedding_service() -> GeminiEmbeddingService:
    """Dependency injection provider for GeminiEmbeddingService."""
    return GeminiEmbeddingService()

