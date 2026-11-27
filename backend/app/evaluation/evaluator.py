"""RAG Evaluation Orchestration Service.

Coordinates multifaceted evaluation of RAG responses:
- Faithfulness (groundedness / hallucination detection)
- Answer Relevancy (completeness and query alignment)
- Context Precision (retrieval quality and signal ratio)
- Context Recall (ground truth coverage in retrieved context)
- Answer Correctness (factual alignment with reference answer)
"""

import logging
from typing import List, Optional
from fastapi import Depends

from backend.app.evaluation.context_precision import ContextPrecisionEvaluator
from backend.app.evaluation.context_recall import ContextRecallEvaluator
from backend.app.evaluation.answer_correctness import AnswerCorrectnessEvaluator
from backend.app.evaluation.faithfulness import FaithfulnessEvaluator
from backend.app.evaluation.relevancy import AnswerRelevancyEvaluator
from backend.app.schemas.evaluation import (
    BenchmarkItem,
    BenchmarkReport,
    BenchmarkRequest,
    EvaluationRequest,
    EvaluationResponse,
)
from backend.app.services.gemini_service import GeminiService, get_gemini_service

logger = logging.getLogger(__name__)


class RAGEvaluationService:
    """Service executing programmatic RAG quality assessments."""

    def __init__(self, gemini_service: Optional[GeminiService] = None):
        self.gemini_service = gemini_service or get_gemini_service()
        self.faithfulness_evaluator = FaithfulnessEvaluator(gemini_service=self.gemini_service)
        self.relevancy_evaluator = AnswerRelevancyEvaluator(gemini_service=self.gemini_service)
        self.precision_evaluator = ContextPrecisionEvaluator(gemini_service=self.gemini_service)
        self.recall_evaluator = ContextRecallEvaluator(gemini_service=self.gemini_service)
        self.correctness_evaluator = AnswerCorrectnessEvaluator(gemini_service=self.gemini_service)

    def evaluate_interaction(self, request: EvaluationRequest) -> EvaluationResponse:
        """Run complete evaluation battery on a single query-answer-context tuple."""
        # 1. Faithfulness & claim verification
        faithfulness_score, claims = self.faithfulness_evaluator.evaluate(
            answer=request.answer,
            contexts=request.contexts,
        )

        # 2. Answer Relevancy
        relevancy_score = self.relevancy_evaluator.evaluate(
            query=request.query,
            answer=request.answer,
        )

        # 3. Context Precision
        precision_score = self.precision_evaluator.evaluate(
            query=request.query,
            contexts=request.contexts,
            ground_truth=request.ground_truth,
        )

        # 4. Optional Context Recall & Answer Correctness (when ground truth reference is provided)
        recall_score = None
        correctness_score = None
        if request.ground_truth and request.ground_truth.strip():
            recall_score = self.recall_evaluator.evaluate(
                query=request.query,
                contexts=request.contexts,
                ground_truth=request.ground_truth,
            )
            correctness_score = self.correctness_evaluator.evaluate(
                query=request.query,
                answer=request.answer,
                ground_truth=request.ground_truth,
            )

        # 5. Overall composite score calculation
        # If ground truth is provided, includes all evaluated components;
        # otherwise uses primary triad (Faithfulness, Relevancy, Precision)
        scores = [faithfulness_score.score, relevancy_score.score, precision_score.score]
        if recall_score:
            scores.append(recall_score.score)
        if correctness_score:
            scores.append(correctness_score.score)
        overall = round(sum(scores) / len(scores), 4)

        # Ensure claims and frontend-compatible aliases are attached
        faithfulness_score.claims = claims
        faithfulness_score.reasoning = faithfulness_score.reason
        relevancy_score.reasoning = relevancy_score.reason
        precision_score.reasoning = precision_score.reason

        return EvaluationResponse(
            faithfulness=faithfulness_score,
            answer_relevancy=relevancy_score,
            context_precision=precision_score,
            context_recall=recall_score,
            answer_correctness=correctness_score,
            overall_score=overall,
            claims=claims,
        )

    def evaluate_benchmark(self, request: BenchmarkRequest) -> BenchmarkReport:
        """Evaluate a dataset of test cases and aggregate quality metrics."""
        results: List[EvaluationResponse] = []

        for item in request.items:
            eval_req = EvaluationRequest(
                query=item.query,
                question=item.query,
                answer=item.answer,
                contexts=item.contexts,
                ground_truth=item.ground_truth,
            )
            report = self.evaluate_interaction(eval_req)
            results.append(report)

        n = len(results)
        if n == 0:
            return BenchmarkReport(
                total_cases=0,
                passed_cases=0,
                mean_faithfulness=0.0,
                mean_answer_relevancy=0.0,
                mean_context_precision=0.0,
                mean_overall_score=0.0,
                results=[],
            )

        mean_f = round(sum(r.faithfulness.score for r in results) / n, 4)
        mean_r = round(sum(r.answer_relevancy.score for r in results) / n, 4)
        mean_p = round(sum(r.context_precision.score for r in results) / n, 4)
        mean_ov = round(sum(r.overall_score for r in results) / n, 4)

        recalls = [r.context_recall.score for r in results if r.context_recall]
        mean_rec = round(sum(recalls) / len(recalls), 4) if recalls else None

        corrects = [r.answer_correctness.score for r in results if r.answer_correctness]
        mean_corr = round(sum(corrects) / len(corrects), 4) if corrects else None

        passed_count = sum(1 for r in results if r.overall_score >= 0.70)

        return BenchmarkReport(
            total_cases=n,
            passed_cases=passed_count,
            mean_faithfulness=mean_f,
            mean_answer_relevancy=mean_r,
            mean_context_precision=mean_p,
            mean_context_recall=mean_rec,
            mean_answer_correctness=mean_corr,
            mean_overall_score=mean_ov,
            results=results,
        )


def get_evaluation_service(
    gemini_service: GeminiService = Depends(get_gemini_service),
) -> RAGEvaluationService:
    """Dependency injection provider for RAGEvaluationService."""
    gs = gemini_service if isinstance(gemini_service, GeminiService) else get_gemini_service()
    return RAGEvaluationService(gemini_service=gs)
