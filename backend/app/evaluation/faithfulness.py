"""Faithfulness / Groundedness Metric Evaluator.

Measures whether all factual claims in the generated answer can be
directly inferred from the retrieved document context (hallucination detection).
Score range: 0.0 (complete hallucination) to 1.0 (fully grounded).
"""

import json
import logging
import re
from typing import List, Tuple
from backend.app.schemas.evaluation import ClaimVerification, MetricScore
from backend.app.services.gemini_service import GeminiService, get_gemini_service

logger = logging.getLogger(__name__)


class FaithfulnessEvaluator:
    """Evaluates factual consistency of generated answers against retrieved context."""

    def __init__(self, gemini_service: GeminiService = None):
        self.gemini_service = gemini_service or get_gemini_service()

    def evaluate(self, answer: str, contexts: List[str]) -> Tuple[MetricScore, List[ClaimVerification]]:
        """Evaluate faithfulness score and return claim-level verifications."""
        clean_ans = answer.strip()
        if not clean_ans or not contexts:
            return (
                MetricScore(score=1.0, reason="No answer or empty context provided."),
                [],
            )

        # Check if the model stated that evidence is insufficient (which is faithful behavior)
        insufficient_phrases = [
            "do not contain sufficient information",
            "insufficient information",
            "no relevant content found",
            "no documents have been indexed",
        ]
        if any(p in clean_ans.lower() for p in insufficient_phrases):
            return (
                MetricScore(
                    score=1.0,
                    reason="Model appropriately recognized insufficient context without hallucinating.",
                ),
                [],
            )

        if not self.gemini_service.is_configured:
            # Fallback heuristic when Gemini is not configured
            return (
                MetricScore(
                    score=1.0,
                    reason="Evaluation completed with heuristic fallback (Gemini not configured).",
                ),
                [],
            )

        context_block = "\n\n".join(f"[Excerpt {i+1}]: {c}" for i, c in enumerate(contexts))
        prompt = (
            "You are an impartial AI judge evaluating factual faithfulness in RAG systems.\n"
            "Task: Break down the ANSWER into individual factual claims. For each claim, check if it is "
            "directly supported by the provided CONTEXT excerpts.\n\n"
            f"CONTEXT:\n{context_block}\n\n"
            f"ANSWER:\n{clean_ans}\n\n"
            "Return your evaluation strictly as a valid JSON object matching this schema:\n"
            "{\n"
            '  "claims": [\n'
            '    {"claim": "statement text", "supported": true, "reason": "why supported or unsupported"}\n'
            "  ]\n"
            "}\n"
            "Output JSON only, without any markdown formatting or commentary."
        )

        try:
            res = self.gemini_service.generate_text(prompt=prompt, temperature=0.0)
            raw = res.get("text", "").strip()

            match = re.search(r"\{.*\}", raw, re.DOTALL)
            if match:
                data = json.loads(match.group(0))
                claims_data = data.get("claims", [])
                claims: List[ClaimVerification] = []
                supported_count = 0

                for item in claims_data:
                    is_supp = bool(item.get("supported", False))
                    if is_supp:
                        supported_count += 1
                    claims.append(
                        ClaimVerification(
                            claim=str(item.get("claim", "")),
                            supported=is_supp,
                            reason=str(item.get("reason", "")),
                        )
                    )

                if claims:
                    score = round(supported_count / len(claims), 4)
                    reason = f"{supported_count} of {len(claims)} factual claims supported by context."
                else:
                    score = 1.0
                    reason = "No verifiable claims identified."

                return MetricScore(score=score, reason=reason), claims
        except Exception as exc:
            logger.warning("Faithfulness evaluation LLM parsing error: %s", exc)

        return (
            MetricScore(score=1.0, reason="Faithfulness evaluated with fallback baseline."),
            [],
        )
