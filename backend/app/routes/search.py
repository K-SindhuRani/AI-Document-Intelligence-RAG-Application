"""Semantic Search Route.

Provides endpoints for vector-based semantic retrieval across indexed document chunks.
"""

import logging
from fastapi import APIRouter, Depends, HTTPException, status

from backend.app.schemas.search import SearchRequest, SearchResponse
from backend.app.services.embedding_service import (
    GeminiEmbeddingService,
    GeminiEmbeddingError,
    get_embedding_service,
)
from backend.app.services.gemini_service import GeminiNotConfiguredError
from backend.app.services.vectorstore_service import (
    VectorStoreService,
    VectorStoreError,
    get_vectorstore_service,
)

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/search", tags=["Search"])


@router.post(
    "",
    response_model=SearchResponse,
    summary="Semantic vector search across indexed documents",
    description=(
        "Converts the search query into a dense vector embedding using Gemini Embedding 2, "
        "and queries ChromaDB for the top K most semantically relevant document chunks. "
        "Returns raw metric distances."
    ),
    responses={
        200: {"description": "Relevant document chunks retrieved"},
        400: {"description": "Invalid query parameters"},
        503: {"description": "Gemini API key not configured"},
        500: {"description": "Embedding or vector search error"},
    },
)
async def semantic_search(
    request: SearchRequest,
    embedding_service: GeminiEmbeddingService = Depends(get_embedding_service),
    vectorstore_service: VectorStoreService = Depends(get_vectorstore_service),
) -> SearchResponse:
    """Execute vector similarity search across document chunks."""
    try:
        # 1. Generate query embedding with task_type='RETRIEVAL_QUERY'
        query_vector = embedding_service.embed_query(request.query)

        # 2. Search ChromaDB
        results = vectorstore_service.search_similar_chunks(
            query_embedding=query_vector,
            top_k=request.top_k,
            document_id=request.document_id,
        )

        return SearchResponse(
            query=request.query,
            total_results=len(results),
            top_k=request.top_k,
            document_id_filter=request.document_id,
            results=results,
            metric_note=(
                "ChromaDB returns metric distances (cosine distance where lower values indicate "
                "closer semantic proximity). Distances are not normalized confidence percentages."
            ),
        )
    except GeminiNotConfiguredError as exc:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail={"error": exc.error_code, "message": exc.message},
        )
    except GeminiEmbeddingError as exc:
        logger.warning("Embedding error during search [%s]: %s", exc.error_code, exc.message)
        raise HTTPException(
            status_code=exc.status_code,
            detail={"error": exc.error_code, "message": exc.message},
        )
    except VectorStoreError as exc:
        logger.error("Vectorstore error during search [%s]: %s", exc.error_code, exc.message)
        raise HTTPException(
            status_code=exc.status_code,
            detail={"error": exc.error_code, "message": exc.message},
        )
    except Exception as exc:
        logger.error("Unexpected error in semantic search: %s", exc, exc_info=True)
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail={
                "error": "SEARCH_FAILURE",
                "message": "An unexpected error occurred while executing semantic search.",
            },
        )

