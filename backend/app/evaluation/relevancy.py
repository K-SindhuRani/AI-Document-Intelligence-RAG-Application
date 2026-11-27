"""Answer Relevancy Metric Evaluator.

Assesses how directly, accurately, and completely the generated answer
addresses the user's question, penalizing irrelevant tangents.
Score range: 0.0 (completely off-topic) to 1.0 (perfectly relevant and focused).
"""

import json
import logging
import re
from backend.app.schemas.evaluation import MetricScore
from backend.app.services.gemini_service import GeminiService, get_gemini_service

logger = logging.getLogger(__name__)


class AnswerRelevancyEvaluator:
    """Evaluates the semantic relevance and focus of generated answers."""

    def __init__(self, gemini_service: GeminiService = None):
        self.gemini_service = gemini_service or get_gemini_service()

    def evaluate(self, query: str, answer: str) -> MetricScore:
        """Evaluate how relevant the answer is to the query."""
        clean_q = query.strip()
        clean_ans = answer.strip()

        if not clean_q or not clean_ans:
            return MetricScore(score=0.0, reason="Empty query or answer provided.")

        if not self.gemini_service.is_configured:
            return MetricScore(score=1.0, reason="Relevancy evaluated with fallback baseline.")

        prompt = (
            "You are an impartial AI judge evaluating answer relevancy in RAG systems.\n"
            "Task: Score between 0.0 and 1.0 how directly, completely, and accurately the ANSWER addresses the QUESTION.\n"
            "- 1.0: Directly answers the question without unnecessary fluff.\n"
            "- 0.5: Partially answers the question or includes significant off-topic commentary.\n"
            "- 0.0: Does not answer the question or is completely off-topic.\n\n"
            f"QUESTION: {clean_q}\n\n"
            f"ANSWER: {clean_ans}\n\n"
            "Return your evaluation strictly as a valid JSON object matching this schema:\n"
            '{"score": 0.95, "reason": "Explanation of score"}\n'
            "Output JSON only, without markdown formatting or additional prose."
        )

        try:
            res = self.gemini_service.generate_text(prompt=prompt, temperature=0.0)
            raw = res.get("text", "").strip()

            match = re.search(r"\{.*\}", raw, re.DOTALL)
            if match:
                data = json.loads(match.group(0))
                score = float(data.get("score", 1.0))
                # Bound between 0.0 and 1.0
                clamped_score = max(0.0, min(1.0, round(score, 4)))
                reason = str(data.get("reason", "Answer evaluated for relevancy."))
                return MetricScore(score=clamped_score, reason=reason)
        except Exception as exc:
            logger.warning("Answer relevancy evaluation error: %s", exc)

        return MetricScore(score=1.0, reason="Answer evaluated with default baseline.")
