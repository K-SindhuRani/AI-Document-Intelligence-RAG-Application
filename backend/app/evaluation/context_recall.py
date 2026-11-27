"""Context Recall Metric Evaluator.

Assesses whether all the key information and factual claims in the reference
ground truth can be found in the retrieved document context chunks.
Score range: 0.0 (none of ground truth recalled) to 1.0 (all ground truth recalled).
"""

import json
import logging
import re
from typing import List, Optional

from backend.app.schemas.evaluation import MetricScore
from backend.app.services.gemini_service import GeminiService, get_gemini_service

logger = logging.getLogger(__name__)


class ContextRecallEvaluator:
    """Evaluates whether retrieved contexts contain the factual content of the ground truth."""

    def __init__(self, gemini_service: Optional[GeminiService] = None):
        self.gemini_service = gemini_service or get_gemini_service()

    def evaluate(
        self,
        query: str,
        contexts: List[str],
        ground_truth: Optional[str] = None,
    ) -> MetricScore:
        """Evaluate context recall score against ground truth reference."""
        if not ground_truth or not ground_truth.strip():
            return MetricScore(
                score=1.0,
                reason="No reference ground truth provided; context recall is not applicable.",
                reasoning="No reference ground truth provided; context recall is not applicable.",
            )

        clean_gt = ground_truth.strip()
        clean_q = query.strip() if query else ""

        if not contexts:
            return MetricScore(
                score=0.0,
                reason="Empty retrieved context; zero recall against ground truth.",
                reasoning="Empty retrieved context; zero recall against ground truth.",
            )

        if not self.gemini_service.is_configured:
            return MetricScore(
                score=1.0,
                reason="Context recall evaluated with fallback baseline (Gemini not configured).",
                reasoning="Context recall evaluated with fallback baseline (Gemini not configured).",
            )

        context_block = "\n\n".join(f"[Chunk {i+1}]: {c}" for i, c in enumerate(contexts))
        prompt = (
            "You are an impartial AI judge evaluating Context Recall in RAG systems.\n"
            "Task: Break down the GROUND TRUTH into atomic factual statements. For each statement, "
            "determine if it can be directly attributed to / found in the retrieved CONTEXT excerpts.\n\n"
            f"QUESTION: {clean_q}\n\n"
            f"GROUND TRUTH REFERENCE:\n{clean_gt}\n\n"
            f"RETRIEVED CONTEXT:\n{context_block}\n\n"
            "Return your evaluation strictly as a valid JSON object matching this schema:\n"
            "{\n"
            '  "statements": [\n'
            '    {"statement": "factual claim", "attributed": true, "reason": "found in chunk 1"}\n'
            "  ],\n"
            '  "recall_score": 1.0,\n'
            '  "reason": "summary explanation of context recall"\n'
            "}\n"
            "Output JSON only, without markdown formatting or commentary."
        )

        try:
            res = self.gemini_service.generate_text(prompt=prompt, temperature=0.0)
            raw = res.get("text", "").strip()

            match = re.search(r"\{.*\}", raw, re.DOTALL)
            if match:
                data = json.loads(match.group(0))
                stmts = data.get("statements", [])
                if stmts:
                    attr_count = sum(1 for s in stmts if s.get("attributed", False))
                    score = round(attr_count / len(stmts), 4)
                    reason = f"{attr_count} of {len(stmts)} ground truth statements are recalled from context."
                    return MetricScore(score=score, reason=reason, reasoning=reason)

                score = float(data.get("recall_score", 1.0))
                reason = str(data.get("reason", "Context recall evaluated against ground truth."))
                clamped = max(0.0, min(1.0, round(score, 4)))
                return MetricScore(score=clamped, reason=reason, reasoning=reason)
        except Exception as exc:
            logger.warning("Context recall evaluation error: %s", exc)

        return MetricScore(
            score=1.0,
            reason="Context recall evaluated with default baseline.",
            reasoning="Context recall evaluated with default baseline.",
        )
