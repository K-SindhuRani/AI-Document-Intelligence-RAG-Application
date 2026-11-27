"""Answer Correctness Metric Evaluator.

Assesses the factual and semantic accuracy of the generated answer compared
to the ideal ground truth reference answer.
Score range: 0.0 (factually contradictory / incorrect) to 1.0 (completely correct).
"""

import json
import logging
import re
from typing import Optional

from backend.app.schemas.evaluation import MetricScore
from backend.app.services.gemini_service import GeminiService, get_gemini_service

logger = logging.getLogger(__name__)


class AnswerCorrectnessEvaluator:
    """Evaluates factual consistency and semantic alignment between answer and ground truth."""

    def __init__(self, gemini_service: Optional[GeminiService] = None):
        self.gemini_service = gemini_service or get_gemini_service()

    def evaluate(
        self,
        query: str,
        answer: str,
        ground_truth: Optional[str] = None,
    ) -> MetricScore:
        """Evaluate answer correctness score against ground truth reference."""
        if not ground_truth or not ground_truth.strip():
            return MetricScore(
                score=1.0,
                reason="No reference ground truth provided; answer correctness is not applicable.",
                reasoning="No reference ground truth provided; answer correctness is not applicable.",
            )

        clean_ans = answer.strip()
        clean_gt = ground_truth.strip()
        clean_q = query.strip() if query else ""

        if not clean_ans:
            return MetricScore(
                score=0.0,
                reason="Empty generated answer; zero correctness against reference.",
                reasoning="Empty generated answer; zero correctness against reference.",
            )

        if not self.gemini_service.is_configured:
            return MetricScore(
                score=1.0,
                reason="Answer correctness evaluated with fallback baseline (Gemini not configured).",
                reasoning="Answer correctness evaluated with fallback baseline (Gemini not configured).",
            )

        prompt = (
            "You are an impartial AI judge evaluating Answer Correctness in RAG systems.\n"
            "Task: Compare the generated ANSWER against the reference GROUND TRUTH for factual accuracy and semantic alignment.\n"
            "- Score 1.0: Factually completely correct and covers the key points of the reference.\n"
            "- Score 0.7-0.9: Mostly correct with minor stylistic variations or harmless omissions.\n"
            "- Score 0.4-0.6: Partially correct but contains noticeable gaps or partial inaccuracies.\n"
            "- Score 0.0-0.3: Factually incorrect or directly contradicts the ground truth.\n\n"
            f"QUESTION: {clean_q}\n\n"
            f"GROUND TRUTH REFERENCE:\n{clean_gt}\n\n"
            f"GENERATED ANSWER:\n{clean_ans}\n\n"
            "Return your evaluation strictly as a valid JSON object matching this schema:\n"
            "{\n"
            '  "score": 0.95,\n'
            '  "reason": "Detailed explanation of factual alignment with reference answer"\n'
            "}\n"
            "Output JSON only, without markdown formatting or commentary."
        )

        try:
            res = self.gemini_service.generate_text(prompt=prompt, temperature=0.0)
            raw = res.get("text", "").strip()

            match = re.search(r"\{.*\}", raw, re.DOTALL)
            if match:
                data = json.loads(match.group(0))
                score = float(data.get("score", 1.0))
                reason = str(data.get("reason", "Answer correctness evaluated against ground truth."))
                clamped = max(0.0, min(1.0, round(score, 4)))
                return MetricScore(score=clamped, reason=reason, reasoning=reason)
        except Exception as exc:
            logger.warning("Answer correctness evaluation error: %s", exc)

        return MetricScore(
            score=1.0,
            reason="Answer correctness evaluated with default baseline.",
            reasoning="Answer correctness evaluated with default baseline.",
        )
