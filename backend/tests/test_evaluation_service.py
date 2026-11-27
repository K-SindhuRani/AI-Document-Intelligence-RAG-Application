"""Unit Tests for RAG Evaluation Service and Metrics."""

from unittest.mock import MagicMock
import pytest

from backend.app.evaluation.context_precision import ContextPrecisionEvaluator
from backend.app.evaluation.evaluator import RAGEvaluationService
from backend.app.evaluation.faithfulness import FaithfulnessEvaluator
from backend.app.evaluation.relevancy import AnswerRelevancyEvaluator
from backend.app.schemas.evaluation import BenchmarkItem, BenchmarkRequest, EvaluationRequest
from backend.app.services.gemini_service import GeminiService


def test_faithfulness_insufficient_information_fallback():
    """Verify that acknowledging insufficient information receives a perfect faithfulness score."""
    evaluator = FaithfulnessEvaluator()
    score, claims = evaluator.evaluate(
        answer="The provided document(s) do not contain sufficient information to answer this question.",
        contexts=["Context excerpt 1", "Context excerpt 2"],
    )
    assert score.score == 1.0
    assert "insufficient context" in score.reason


def test_faithfulness_evaluator_grounded_claims():
    """Verify that supported factual claims receive high faithfulness score."""
    mock_gemini = MagicMock(spec=GeminiService)
    mock_gemini.is_configured = True
    mock_gemini.generate_text.return_value = {
        "success": True,
        "text": (
            '{"claims": ['
            '{"claim": "Revenue increased by 12%", "supported": true, "reason": "stated in excerpt 1"},'
            '{"claim": "Operating costs fell by 4%", "supported": true, "reason": "stated in excerpt 2"}'
            ']}'
        ),
    }

    evaluator = FaithfulnessEvaluator(gemini_service=mock_gemini)
    score, claims = evaluator.evaluate(
        answer="Revenue increased by 12% and operating costs fell by 4%.",
        contexts=["Revenue increased by 12% in Q3.", "Operating costs fell by 4% due to efficiency."],
    )

    assert score.score == 1.0
    assert len(claims) == 2
    assert all(c.supported for c in claims)


def test_faithfulness_evaluator_hallucinated_claims():
    """Verify that unsupported claims penalize faithfulness score."""
    mock_gemini = MagicMock(spec=GeminiService)
    mock_gemini.is_configured = True
    mock_gemini.generate_text.return_value = {
        "success": True,
        "text": (
            '{"claims": ['
            '{"claim": "Revenue was $5M", "supported": true, "reason": "in text"},'
            '{"claim": "Company bought competitor", "supported": false, "reason": "never mentioned"}'
            ']}'
        ),
    }

    evaluator = FaithfulnessEvaluator(gemini_service=mock_gemini)
    score, claims = evaluator.evaluate(
        answer="Revenue was $5M and company bought competitor.",
        contexts=["Revenue reached $5M."],
    )

    assert score.score == 0.5
    assert len(claims) == 2
    assert claims[0].supported is True
    assert claims[1].supported is False


def test_answer_relevancy_evaluator():
    """Verify answer relevancy scoring via LLM evaluation."""
    mock_gemini = MagicMock(spec=GeminiService)
    mock_gemini.is_configured = True
    mock_gemini.generate_text.return_value = {
        "success": True,
        "text": '{"score": 0.95, "reason": "Directly and accurately answers the question."}',
    }

    evaluator = AnswerRelevancyEvaluator(gemini_service=mock_gemini)
    score = evaluator.evaluate(
        query="What is the GDP of Germany?",
        answer="The GDP of Germany is approximately $4.4 trillion USD.",
    )

    assert score.score == 0.95
    assert "Directly" in score.reason


def test_context_precision_evaluator():
    """Verify context precision calculates relevant chunk ratio."""
    mock_gemini = MagicMock(spec=GeminiService)
    mock_gemini.is_configured = True
    mock_gemini.generate_text.return_value = {
        "success": True,
        "text": (
            '{"chunk_evaluations": ['
            '{"chunk_index": 1, "relevant": true, "reason": "key details"},'
            '{"chunk_index": 2, "relevant": false, "reason": "unrelated history"}'
            ']}'
        ),
    }

    evaluator = ContextPrecisionEvaluator(gemini_service=mock_gemini)
    score = evaluator.evaluate(
        query="What is the net profit?",
        contexts=["Net profit was $1.2B.", "The office was built in 1995."],
    )

    assert score.score == 0.5
    assert "1 of 2 retrieved chunks are relevant" in score.reason


def test_rag_evaluation_service_composite_score():
    """Verify composite evaluation report calculates composite overall score."""
    mock_gemini = MagicMock(spec=GeminiService)
    mock_gemini.is_configured = True

    # Return different mock results for the sequential evaluations
    mock_gemini.generate_text.side_effect = [
        # 1. Faithfulness
        {"success": True, "text": '{"claims": [{"claim": "C1", "supported": true, "reason": "ok"}]}'},
        # 2. Relevancy
        {"success": True, "text": '{"score": 0.90, "reason": "relevant"}'},
        # 3. Context Precision
        {"success": True, "text": '{"chunk_evaluations": [{"chunk_index": 1, "relevant": true}]}'},
    ]

    service = RAGEvaluationService(gemini_service=mock_gemini)
    res = service.evaluate_interaction(
        EvaluationRequest(
            query="What is the revenue?",
            answer="Revenue is $10M.",
            contexts=["Revenue is $10M."],
        )
    )

    assert res.faithfulness.score == 1.0
    assert res.answer_relevancy.score == 0.90
    assert res.context_precision.score == 1.0
    # Mean of (1.0 + 0.9 + 1.0) / 3 = 0.9667
    assert 0.96 <= res.overall_score <= 0.97


def test_rag_evaluation_service_benchmark():
    """Verify batch benchmark evaluation aggregates metrics over multiple items."""
    mock_gemini = MagicMock(spec=GeminiService)
    mock_gemini.is_configured = True
    mock_gemini.generate_text.side_effect = [
        # Case 1
        {"success": True, "text": '{"claims": [{"claim": "C1", "supported": true}]}'},
        {"success": True, "text": '{"score": 1.0, "reason": "perfect"}'},
        {"success": True, "text": '{"chunk_evaluations": [{"chunk_index": 1, "relevant": true}]}'},
        # Case 2
        {"success": True, "text": '{"claims": [{"claim": "C2", "supported": false}]}'},
        {"success": True, "text": '{"score": 0.5, "reason": "partial"}'},
        {"success": True, "text": '{"chunk_evaluations": [{"chunk_index": 1, "relevant": false}]}'},
    ]

    service = RAGEvaluationService(gemini_service=mock_gemini)
    report = service.evaluate_benchmark(
        BenchmarkRequest(
            items=[
                BenchmarkItem(query="Q1", answer="A1", contexts=["C1"]),
                BenchmarkItem(query="Q2", answer="A2", contexts=["C2"]),
            ]
        )
    )

    assert report.total_cases == 2
    # Case 1: 1.0, 1.0, 1.0 (mean=1.0)
    # Case 2: 0.0, 0.5, 0.0 (mean=0.1667)
    # Mean faithfulness: (1.0 + 0.0) / 2 = 0.5
    assert report.mean_faithfulness == 0.5
    assert report.mean_answer_relevancy == 0.75
