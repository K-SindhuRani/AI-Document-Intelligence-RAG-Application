"""Integration Tests for RAG Evaluation API Endpoints."""

from unittest.mock import MagicMock
import pytest
from starlette.testclient import TestClient

from backend.app.evaluation.evaluator import RAGEvaluationService, get_evaluation_service
from backend.app.main import app
from backend.app.schemas.evaluation import EvaluationResponse, MetricScore

client = TestClient(app)


def test_evaluation_api_empty_payload_rejected():
    """Verify empty or missing fields return 422 Unprocessable Entity."""
    res = client.post("/api/v1/evaluation/evaluate", json={"query": ""})
    assert res.status_code == 422


def test_evaluation_api_evaluate_successful():
    """Verify POST /api/v1/evaluation/evaluate returns structured metrics."""
    mock_service = MagicMock(spec=RAGEvaluationService)
    mock_service.evaluate_interaction.return_value = EvaluationResponse(
        faithfulness=MetricScore(score=1.0, reason="Grounded in context"),
        answer_relevancy=MetricScore(score=0.95, reason="Directly answers query"),
        context_precision=MetricScore(score=1.0, reason="High signal ratio"),
        overall_score=0.9833,
        claims=[],
    )

    app.dependency_overrides[get_evaluation_service] = lambda: mock_service
    try:
        res = client.post(
            "/api/v1/evaluation/evaluate",
            json={
                "query": "What is the policy limit?",
                "answer": "The policy limit is $1,000,000 per occurrence.",
                "contexts": ["Section 4: The policy limit is $1,000,000 per occurrence."],
            },
        )
        assert res.status_code == 200
        data = res.json()
        assert data["faithfulness"]["score"] == 1.0
        assert data["answer_relevancy"]["score"] == 0.95
        assert data["context_precision"]["score"] == 1.0
        assert data["overall_score"] == 0.9833
    finally:
        app.dependency_overrides.pop(get_evaluation_service, None)


def test_evaluation_api_benchmark_successful():
    """Verify POST /api/v1/evaluation/benchmark aggregates metrics across items."""
    mock_service = MagicMock(spec=RAGEvaluationService)
    mock_service.evaluate_benchmark.return_value = {
        "total_cases": 1,
        "mean_faithfulness": 0.9,
        "mean_answer_relevancy": 0.85,
        "mean_context_precision": 0.8,
        "mean_overall_score": 0.85,
        "results": [
            {
                "faithfulness": {"score": 0.9, "reason": "mostly supported"},
                "answer_relevancy": {"score": 0.85, "reason": "relevant"},
                "context_precision": {"score": 0.8, "reason": "good signal"},
                "overall_score": 0.85,
                "claims": [],
            }
        ],
    }

    app.dependency_overrides[get_evaluation_service] = lambda: mock_service
    try:
        res = client.post(
            "/api/v1/evaluation/benchmark",
            json={
                "items": [
                    {
                        "query": "What are the terms?",
                        "answer": "Terms are net 30 days.",
                        "contexts": ["Invoices are payable within 30 days."],
                    }
                ]
            },
        )
        assert res.status_code == 200
        data = res.json()
        assert data["total_cases"] == 1
        assert data["mean_faithfulness"] == 0.9
        assert len(data["results"]) == 1
    finally:
        app.dependency_overrides.pop(get_evaluation_service, None)
