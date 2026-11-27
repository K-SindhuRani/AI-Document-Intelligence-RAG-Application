"""RAG Quality Evaluation Routes.

Provides endpoints for quantifying Faithfulness (hallucination detection),
Answer Relevancy, and Context Precision.
"""

import logging
from fastapi import APIRouter, Depends, HTTPException, status

from backend.app.evaluation.evaluator import RAGEvaluationService, get_evaluation_service
from backend.app.schemas.evaluation import (
    BenchmarkReport,
    BenchmarkRequest,
    EvaluationRequest,
    EvaluationResponse,
)
from backend.app.services.gemini_service import GeminiNotConfiguredError, GeminiServiceError

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/evaluation", tags=["RAG Evaluation"])


@router.post(
    "/evaluate",
    response_model=EvaluationResponse,
    status_code=status.HTTP_200_OK,
    summary="Evaluate RAG output quality",
    description=(
        "Scores a RAG answer on Faithfulness (hallucination detection), Answer Relevancy, "
        "and Context Precision using structured LLM-as-a-judge evaluation."
    ),
    responses={
        200: {"description": "Evaluation battery completed with component and overall scores"},
        400: {"description": "Bad Request - Empty input or invalid parameters"},
        500: {"description": "Internal Server Error - Evaluation execution failed"},
    },
)
async def evaluate_rag_output(
    request: EvaluationRequest,
    eval_service: RAGEvaluationService = Depends(get_evaluation_service),
) -> EvaluationResponse:
    """Evaluate a single RAG query-answer-context interaction."""
    try:
        return eval_service.evaluate_interaction(request)
    except GeminiNotConfiguredError as exc:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail={"error": exc.error_code, "message": exc.message},
        )
    except GeminiServiceError as exc:
        raise HTTPException(
            status_code=exc.status_code,
            detail={"error": exc.error_code, "message": exc.message},
        )
    except Exception as exc:
        logger.error("RAG evaluation failure: %s", exc, exc_info=True)
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail={"error": "EVALUATION_ERROR", "message": f"Evaluation failed: {str(exc)}"},
        )


@router.post(
    "/benchmark",
    response_model=BenchmarkReport,
    status_code=status.HTTP_200_OK,
    summary="Run benchmark evaluation over dataset",
    description="Batch evaluates a collection of test questions and calculates aggregate mean scores across all metrics.",
)
async def evaluate_rag_benchmark(
    request: BenchmarkRequest,
    eval_service: RAGEvaluationService = Depends(get_evaluation_service),
) -> BenchmarkReport:
    """Run benchmark evaluation over multiple test cases."""
    try:
        return eval_service.evaluate_benchmark(request)
    except Exception as exc:
        logger.error("RAG benchmark failure: %s", exc, exc_info=True)
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail={"error": "BENCHMARK_ERROR", "message": f"Benchmark failed: {str(exc)}"},
        )
