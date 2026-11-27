"""LangGraph Agent Nodes for Document Research Workflow.

Implements modular node functions for query analysis, query decomposition,
retrieval, relevance evaluation, bounded retry, grounded answer synthesis,
and citation validation.
"""

import json
import logging
import re
from typing import Any, Dict, List, Optional
from fastapi import Depends

from backend.app.agent.state import AgentState
from backend.app.agent.tools import DocumentAgentTools, get_agent_tools
from backend.app.config import get_settings, Settings
from backend.app.rag.prompt_templates import RAG_SYSTEM_INSTRUCTION, build_rag_prompt
from backend.app.schemas.search import SearchResultItem
from backend.app.services.gemini_service import (
    GeminiNotConfiguredError,
    GeminiService,
    GeminiServiceError,
    get_gemini_service,
)

logger = logging.getLogger(__name__)


class AgentNodes:
    """Encapsulates node execution logic for the LangGraph research agent."""

    def __init__(
        self,
        gemini_service: Optional[GeminiService] = None,
        tools: Optional[DocumentAgentTools] = None,
        settings: Optional[Settings] = None,
    ):
        self.settings = settings or get_settings()
        self.gemini_service = gemini_service or get_gemini_service()
        self.tools = tools or get_agent_tools()

    def query_analyzer_node(self, state: AgentState) -> Dict[str, Any]:
        """Analyze intent, expand semantic domain queries, and rewrite follow-up questions."""
        user_message = state.get("user_message", "").strip()
        history = state.get("conversation_history", [])

        # Limit conversation history to configured recent turns
        max_turns = self.settings.max_conversation_history_turns
        recent_history = history[-max_turns:] if history else []

        target_query = user_message
        intent = "new_question"

        if recent_history:
            # Check for conversational follow-up indicators
            follow_up_cues = ["it", "its", "they", "their", "that", "those", "previous", "earlier", "also", "what about", "expand", "why"]
            lower_msg = user_message.lower()
            is_follow_up = any(re.search(rf"\b{re.escape(cue)}\b", lower_msg) for cue in follow_up_cues)

            if is_follow_up and self.gemini_service.is_configured:
                # Synthesize context-aware standalone search query
                prompt = (
                    "Given the following recent conversation history and follow-up question, "
                    "generate a single self-contained search query suitable for document retrieval. "
                    "Resolve all pronouns and references. Return ONLY the rewritten query text.\n\n"
                    f"History:\n"
                    + "\n".join(f"{h.get('role', 'user')}: {h.get('content', '')}" for h in recent_history)
                    + f"\n\nFollow-up: {user_message}\n"
                    "Standalone Search Query:"
                )

                try:
                    res = self.gemini_service.generate_text(
                        prompt=prompt,
                        model_name=self.settings.gemini_model,
                        temperature=0.0,
                    )
                    target_query = res.get("text", "").strip() or user_message
                    intent = "follow_up"
                    logger.info("Rewrote follow-up question '%s' to '%s'", user_message, target_query)
                except Exception as exc:
                    logger.warning("Query rewriting fallback to original: %s", exc)
                    target_query = user_message
                    intent = "follow_up"
            elif is_follow_up:
                intent = "follow_up"

        # Semantic query understanding: Map natural language expressions to expected document section terms
        expanded_queries = [target_query]
        lower_target = target_query.lower()

        # Semantic domain heuristics for document & resume structures
        semantic_patterns = [
            (
                r"\b(skills|technologies|tech|stack|languages|programming|frameworks|tools|developer tools|libraries|technical background|technical areas)\b",
                "Technical Skills, Programming Languages, Frameworks, Tools, Technologies",
            ),
            (
                r"\b(projects|developed|built|created|portfolio|implementation|applications|systems)\b",
                "Projects, Technical Projects, Academic Projects, Project Experience",
            ),
            (
                r"\b(education|qualification|qualifications|degree|university|college|gpa|academics|studies|studied)\b",
                "Education, Academic Qualifications, Degree, University",
            ),
            (
                r"\b(experience|internship|internships|employment|work history|job history|career)\b",
                "Work Experience, Professional Experience, Employment, Internships",
            ),
            (
                r"\b(profile|summary|bio|background|objective|overview)\b",
                "Professional Summary, Profile, Background, Objective",
            ),
            (
                r"\b(certifications|certificates|licenses|achievements|awards|honors)\b",
                "Certifications, Licenses, Achievements, Honors, Awards",
            ),
        ]

        for pattern, expansion in semantic_patterns:
            if re.search(pattern, lower_target):
                if expansion not in expanded_queries:
                    expanded_queries.append(expansion)
                break

        return {
            "intent": intent,
            "search_queries": expanded_queries,
            "retry_count": 0,
        }

    def query_decomposer_node(self, state: AgentState) -> Dict[str, Any]:
        """Decompose multi-part complex questions into targeted sub-queries."""
        queries = state.get("search_queries", [state.get("user_message", "")])
        primary_query = queries[0] if queries else state.get("user_message", "")

        # Quick heuristic: if query is short and lacks conjunctions/comparisons, keep as-is
        lower = primary_query.lower()
        if len(primary_query.split()) < 12 and not any(kw in lower for kw in ["compare", "versus", "vs", "and also", "as well as", "both"]):
            return {"search_queries": [primary_query]}

        if not self.gemini_service.is_configured:
            return {"search_queries": [primary_query]}

        prompt = (
            "Analyze whether the following document research question requires searching multiple distinct aspects. "
            "If it is complex or comparative, split it into 2 to 3 targeted, concise sub-queries. "
            "If it is simple, return just the original query. "
            "Output your answer strictly as a JSON list of strings, for example: [\"query 1\", \"query 2\"]\n\n"
            f"Question: {primary_query}"
        )

        try:
            res = self.gemini_service.generate_text(
                prompt=prompt,
                model_name=self.settings.gemini_model,
                temperature=0.0,
            )
            raw = res.get("text", "").strip()
            # Extract JSON array
            match = re.search(r"\[.*\]", raw, re.DOTALL)
            if match:
                parsed = json.loads(match.group(0))
                if isinstance(parsed, list) and all(isinstance(q, str) for q in parsed) and parsed:
                    logger.info("Decomposed '%s' into %d sub-queries", primary_query, len(parsed))
                    return {"search_queries": [q.strip() for q in parsed if q.strip()]}
        except Exception as exc:
            logger.warning("Query decomposition fallback: %s", exc)

        return {"search_queries": [primary_query]}

    def document_retriever_node(self, state: AgentState) -> Dict[str, Any]:
        """Retrieve relevant chunks across all search queries and deduplicate by chunk_id."""
        search_queries = state.get("search_queries", [state.get("user_message", "")])
        document_id = state.get("document_id")

        dedup_map: Dict[str, SearchResultItem] = {}
        for q in search_queries:
            results = self.tools.search_documents(
                query=q,
                document_id=document_id,
                top_k=5,
            )
            for item in results:
                if item.chunk_id not in dedup_map:
                    dedup_map[item.chunk_id] = item
                else:
                    # Keep the record with lower distance
                    if item.distance < dedup_map[item.chunk_id].distance:
                        dedup_map[item.chunk_id] = item

        # Sort by distance (lower cosine distance = closer relevance)
        sorted_chunks = sorted(dedup_map.values(), key=lambda x: x.distance)
        chunks_dicts = [item.model_dump() for item in sorted_chunks]

        return {"retrieved_chunks": chunks_dicts}

    def relevance_evaluator_node(self, state: AgentState) -> Dict[str, Any]:
        """Evaluate whether retrieved evidence is sufficient based on distance threshold."""
        # 1. Check if database has any chunks at all
        if self.tools.total_chunks_count() == 0:
            return {"relevance_status": "no_documents"}

        chunks = state.get("retrieved_chunks", [])
        if not chunks:
            return {"relevance_status": "insufficient"}

        threshold = self.settings.relevance_distance_threshold
        # In cosine distance: lower is better. Check if top chunk meets threshold
        best_distance = min(c.get("distance", 999.0) for c in chunks)
        if best_distance <= threshold:
            return {"relevance_status": "sufficient"}

        return {"relevance_status": "insufficient"}

    def controlled_retry_node(self, state: AgentState) -> Dict[str, Any]:
        """Perform a single controlled retry to expand retrieval with broader concepts before falling back."""
        retry_count = state.get("retry_count", 0) + 1
        user_message = state.get("user_message", "")
        document_id = state.get("document_id")

        retry_query = user_message
        if self.gemini_service.is_configured:
            prompt = (
                "A document vector search for this user query returned insufficient evidence. "
                "Generate a single broader search query using high-level concepts, document headings, and domain keywords "
                "to locate relevant sections in the document. Output ONLY the search query text.\n\n"
                f"Original Question: {user_message}\n"
                "Broader Search Query:"
            )
            try:
                res = self.gemini_service.generate_text(
                    prompt=prompt,
                    model_name=self.settings.gemini_model,
                    temperature=0.0,
                )
                broader = res.get("text", "").strip()
                if broader:
                    retry_query = broader
                    logger.info("Controlled retry broadened query '%s' to '%s'", user_message, retry_query)
            except Exception as exc:
                logger.warning("Controlled retry query generation fallback: %s", exc)

        if retry_query == user_message:
            # Fallback: extract meaningful keywords without stopwords
            stopwords = {"what", "which", "tell", "about", "have", "with", "from", "that", "this", "does", "where", "show", "give", "list", "are", "the"}
            words = [w for w in re.findall(r"\b\w+\b", user_message.lower()) if len(w) > 2 and w not in stopwords]
            if words:
                retry_query = " ".join(words)
            else:
                retry_query = re.sub(r"[^\w\s]", " ", user_message).strip()

        new_results = self.tools.search_documents(
            query=retry_query,
            document_id=document_id,
            top_k=8,  # retrieve broader candidate pool on retry
        )

        existing_chunks = state.get("retrieved_chunks", [])
        existing_ids = {c.get("chunk_id") for c in existing_chunks}

        merged = list(existing_chunks)
        for item in new_results:
            if item.chunk_id not in existing_ids:
                merged.append(item.model_dump())
                existing_ids.add(item.chunk_id)

        merged.sort(key=lambda x: x.get("distance", 999.0))
        return {
            "retry_count": retry_count,
            "retrieved_chunks": merged,
        }

    def answer_generator_node(self, state: AgentState) -> Dict[str, Any]:
        """Synthesize answer strictly grounded in retrieved evidence."""
        rel_status = state.get("relevance_status", "insufficient")
        user_message = state.get("user_message", "")

        if rel_status == "no_documents":
            return {
                "generated_answer": "No documents have been indexed yet. Please upload and index a PDF document before asking questions.",
                "workflow_status": "no_documents",
            }

        if rel_status == "insufficient":
            return {
                "generated_answer": "The provided document(s) do not contain sufficient information to answer this question.",
                "workflow_status": "insufficient_evidence",
            }

        chunks_data = state.get("retrieved_chunks", [])
        # Reconstruct SearchResultItem objects for prompt builder
        items = [SearchResultItem(**c) for c in chunks_data]
        prompt = build_rag_prompt(question=user_message, chunks=items)

        try:
            res = self.gemini_service.generate_text(
                prompt=prompt,
                model_name=self.settings.gemini_model,
                system_instruction=RAG_SYSTEM_INSTRUCTION,
                temperature=0.2,
            )
            answer_text = res.get("text", "").strip()
            if not answer_text:
                answer_text = "The provided document(s) do not contain sufficient information to answer this question."

            return {
                "generated_answer": answer_text,
                "workflow_status": "success",
            }
        except (GeminiNotConfiguredError, GeminiServiceError):
            raise
        except Exception as exc:
            logger.error("Answer generation failed in agent node: %s", exc)
            return {
                "generated_answer": "An error occurred while generating the answer from the document context.",
                "workflow_status": "error",
                "error": str(exc),
            }

    def citation_validator_node(self, state: AgentState) -> Dict[str, Any]:
        """Validate generated citations against retrieved chunks, eliminating hallucinations."""
        raw_answer = state.get("generated_answer", "")
        retrieved = state.get("retrieved_chunks", [])

        if not retrieved or state.get("workflow_status") != "success":
            return {"citations": []}

        # Build lookup set of valid (filename, page_number) and valid pages
        valid_pages_by_doc: Dict[str, set[int]] = {}
        valid_pages: set[int] = set()
        for c in retrieved:
            fname = c.get("filename", "")
            pnum = int(c.get("page_number", 0))
            valid_pages.add(pnum)
            valid_pages_by_doc.setdefault(fname.lower(), set()).add(pnum)

        # Match citations in generated answer
        # Supports [Doc: filename, Page X] and [Page X]
        doc_page_pattern = re.compile(r"\[(?:Doc:\s*([^,\]]+),\s*)?Page\s*(\d+)\]", re.IGNORECASE)
        found_matches = doc_page_pattern.findall(raw_answer)

        validated_citations: List[Dict[str, Any]] = []
        cited_chunk_ids: set[str] = set()

        if found_matches:
            for doc_name, page_str in found_matches:
                p = int(page_str)
                doc_clean = doc_name.strip().lower() if doc_name else ""

                for c in retrieved:
                    c_p = int(c.get("page_number", 0))
                    c_file = str(c.get("filename", "")).lower()

                    if c_p == p and (not doc_clean or doc_clean in c_file):
                        if c.get("chunk_id") not in cited_chunk_ids:
                            cited_chunk_ids.add(c.get("chunk_id"))
                            snippet = c.get("text", "").strip()
                            if len(snippet) > 250:
                                snippet = snippet[:250] + "..."
                            validated_citations.append({
                                "chunk_id": c.get("chunk_id"),
                                "document_id": c.get("document_id"),
                                "filename": c.get("filename"),
                                "page_number": c_p,
                                "chunk_index": c.get("chunk_index"),
                                "snippet": snippet,
                                "distance": c.get("distance"),
                            })

        # If model answered without explicit brackets or citations, attribute top retrieved chunks
        if not validated_citations and retrieved:
            for c in retrieved[:3]:
                snippet = c.get("text", "").strip()
                if len(snippet) > 250:
                    snippet = snippet[:250] + "..."
                validated_citations.append({
                    "chunk_id": c.get("chunk_id"),
                    "document_id": c.get("document_id"),
                    "filename": c.get("filename"),
                    "page_number": int(c.get("page_number", 1)),
                    "chunk_index": c.get("chunk_index", 0),
                    "snippet": snippet,
                    "distance": c.get("distance", 0.0),
                })

        return {"citations": validated_citations}


def get_agent_nodes(
    gemini_service: GeminiService = Depends(get_gemini_service),
    tools: DocumentAgentTools = Depends(get_agent_tools),
    settings: Settings = Depends(get_settings),
) -> AgentNodes:
    """Dependency injection provider for AgentNodes."""
    gs = gemini_service if isinstance(gemini_service, GeminiService) else get_gemini_service()
    t = tools if isinstance(tools, DocumentAgentTools) else get_agent_tools()
    s = settings if isinstance(settings, Settings) else get_settings()
    return AgentNodes(gemini_service=gs, tools=t, settings=s)

