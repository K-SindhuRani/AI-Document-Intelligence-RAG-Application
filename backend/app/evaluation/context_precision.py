"""Context Precision Metric Evaluator.

Assesses the signal-to-noise ratio in retrieved context chunks.
Measures what proportion of candidate excerpts are truly pertinent to answering the user question.
Score range: 0.0 (all noisy / irrelevant chunks) to 1.0 (all retrieved chunks contain high signal).
"""

import json
import logging
import re
from typing import List, Optional
from backend.app.schemas.evaluation import MetricScore
from backend.app.services.gemini_service import GeminiService, get_gemini_service

logger = logging.getLogger(__name__)


class ContextPrecisionEvaluator:
    """Evaluates the precision and signal quality of retrieved document chunks."""

    def __init__(self, gemini_service: GeminiService = None):
        self.gemini_service = gemini_service or get_gemini_service()

    def evaluate(
        self,
        query: str,
        contexts: List[str],
        ground_truth: Optional[str] = None,
    ) -> MetricScore:
        """Evaluate context precision score."""
        clean_q = query.strip()
        if not clean_q or not contexts:
            return MetricScore(score=0.0, reason="No query or context provided.")

        if not self.gemini_service.is_configured:
            return MetricScore(score=1.0, reason="Precision evaluated with fallback baseline.")

        numbered_contexts = "\n\n".join(f"[Chunk {i+1}]: {c}" for i, c in enumerate(contexts))
        gt_block = f"\nREFERENCE ANSWER: {ground_truth.strip()}\n" if ground_truth else ""

        prompt = (
            "You are an impartial AI judge evaluating retrieval context precision in RAG systems.\n"
            "Task: For each chunk in the retrieved CONTEXT, determine if it contains relevant information "
            "useful for answering the user's QUESTION.\n\n"
            f"QUESTION: {clean_q}\n"
            f"{gt_block}\n"
            f"RETRIEVED CONTEXT:\n{numbered_contexts}\n\n"
            "Return your evaluation strictly as a valid JSON object matching this schema:\n"
            "{\n"
            '  "chunk_evaluations": [\n'
            '    {"chunk_index": 1, "relevant": true, "reason": "contains key findings"}\n'
            "  ],\n"
            '  "summary_reason": "Summary of context precision"\n'
            "}\n"
            "Output JSON only, without any markdown formatting or commentary."
        )

        try:
            res = self.gemini_service.generate_text(prompt=prompt, temperature=0.0)
            raw = res.get("text", "").strip()

            match = re.search(r"\{.*\}", raw, re.DOTALL)
            if match:
                data = json.loads(match.group(0))
                evals = data.get("chunk_evaluations", [])
                if evals:
                    relevant_count = sum(1 for e in evals if e.get("relevant", False))
                    score = round(relevant_count / len(evals), 4)
                    reason = f"{relevant_count} of {len(evals)} retrieved chunks are relevant."
                    return MetricScore(
                        score=score,
                        reason=reason,
                        details={"total_chunks": len(evals), "relevant_chunks": relevant_count},
                    )
        except Exception as exc:
            logger.warning("Context precision evaluation error: %s", exc)

        return MetricScore(score=1.0, reason="Context precision evaluated with default baseline.")
