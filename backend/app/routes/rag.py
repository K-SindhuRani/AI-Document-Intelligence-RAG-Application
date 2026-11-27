"""RAG Question Answering Routes.

Provides endpoints for asking natural language questions across indexed documents
with strictly grounded answers and source citations.
"""

import logging
from fastapi import APIRouter, Depends, HTTPException, status

from backend.app.schemas.rag import RAGQueryRequest, RAGQueryResponse
from backend.app.services.gemini_service import GeminiNotConfiguredError, GeminiServiceError
from backend.app.services.rag_service import (
    RAGService,
    RAGServiceError,
    DocumentNotIndexedError,
    get_rag_service,
)

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/rag", tags=["RAG / Q&A"])


@router.post(
    "/ask",
    response_model=RAGQueryResponse,
    status_code=status.HTTP_200_OK,
    summary="Ask a grounded question across indexed documents",
    description=(
        "Retrieves semantically relevant document chunks from ChromaDB, constructs a "
        "strict hallucination-prevention prompt, and synthesizes an answer using Google Gemini "
        "with page-level citations."
    ),
    responses={
        200: {"description": "Grounded answer synthesized with source citations"},
        400: {"description": "Bad Request - Empty question or invalid parameters"},
        404: {"description": "Not Found - Document ID filter specified is not indexed"},
        429: {"description": "Too Many Requests - Gemini API rate limit or quota exceeded"},
        503: {"description": "Service Unavailable - Gemini API key not configured"},
        500: {"description": "Internal Server Error - Synthesis or retrieval failure"},
    },
)
async def ask_question(
    request: RAGQueryRequest,
    rag_service: RAGService = Depends(get_rag_service),
) -> RAGQueryResponse:
    """Answer a question using grounded context retrieved from indexed documents."""
    try:
        return await rag_service.answer_question(
            question=request.question,
            document_id=request.document_id,
            top_k=request.top_k,
            temperature=request.temperature,
        )
    except GeminiNotConfiguredError as exc:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail={"error": exc.error_code, "message": exc.message},
        )
    except DocumentNotIndexedError as exc:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail={"error": exc.error_code, "message": exc.message},
        )
    except (RAGServiceError, GeminiServiceError) as exc:
        logger.warning("RAG pipeline error [%s]: %s", exc.error_code, exc.message)
        raise HTTPException(
            status_code=exc.status_code,
            detail={"error": exc.error_code, "message": exc.message},
        )
    except Exception as exc:
        logger.error("Unexpected error in RAG question endpoint: %s", exc, exc_info=True)
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail={
                "error": "RAG_PROCESSING_FAILURE",
                "message": "An unexpected error occurred while processing the question.",
            },
        )

