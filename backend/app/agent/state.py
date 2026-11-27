"""LangGraph Agent State Definitions.

Defines typed state models for conversational research workflows.
"""

from typing import Any, Dict, List, Optional
from typing_extensions import TypedDict


class AgentState(TypedDict, total=False):
    """Execution state passed through LangGraph workflow nodes."""

    # Session & Scope
    conversation_id: str
    document_id: Optional[str]
    user_message: str
    conversation_history: List[Dict[str, Any]]

    # Query Analysis & Decomposition
    intent: str  # "new_question" | "follow_up" | "clarification"
    search_queries: List[str]

    # Retrieval & Evidence
    retrieved_chunks: List[Dict[str, Any]]
    relevance_status: str  # "sufficient" | "insufficient" | "no_documents"
    retry_count: int

    # Generation & Attribution
    generated_answer: str
    citations: List[Dict[str, Any]]
    workflow_status: str  # "success" | "insufficient_evidence" | "no_documents" | "error"
    error: Optional[str]
