"""Chat and Conversational Agent Schemas.

Defines request and response schemas for multi-turn LangGraph agent conversations.
"""

from typing import List, Optional
from pydantic import BaseModel, Field

from backend.app.schemas.rag import CitationItem


class ChatRequest(BaseModel):
    """Payload schema for sending a message to the research agent."""

    message: str = Field(
        ...,
        min_length=1,
        max_length=4000,
        description="Natural language question or message for the research assistant",
    )
    conversation_id: Optional[str] = Field(
        default=None,
        description="Optional conversation UUID. If omitted, a new conversation session is created.",
    )
    document_id: Optional[str] = Field(
        default=None,
        description="Optional document UUID to scope queries to a specific document",
    )


class RetrievedChunksSummary(BaseModel):
    """Summary of retrieved context evidence."""

    total_retrieved: int = Field(description="Total candidate chunks retrieved")
    distinct_documents: int = Field(description="Count of distinct document sources")
    pages_covered: List[int] = Field(default_factory=list, description="List of page numbers represented")


class ChatResponse(BaseModel):
    """Structured response from LangGraph research agent."""

    conversation_id: str = Field(description="UUID of the active conversation session")
    answer: str = Field(description="Synthesized answer grounded in document evidence")
    document_id: Optional[str] = Field(default=None, description="Document ID filter applied, if any")
    source_citations: List[CitationItem] = Field(
        default_factory=list,
        description="Structured citations with page numbers and text snippets",
    )
    retrieved_chunks_summary: RetrievedChunksSummary = Field(
        description="Summary of evidence chunks examined during workflow execution",
    )
    workflow_status: str = Field(
        description="Final agent execution status: 'success', 'insufficient_evidence', 'no_documents', or 'error'",
    )
    intent: Optional[str] = Field(default=None, description="Detected intent ('new_question' or 'follow_up')")
    search_queries: List[str] = Field(default_factory=list, description="Queries searched by the agent")
    processing_time_seconds: Optional[float] = Field(default=None, description="Total execution time in seconds")


class ChatMessageItem(BaseModel):
    """Individual message in conversation history."""

    id: Optional[int] = None
    role: str = Field(description="Message author role: 'user' or 'assistant'")
    content: str = Field(description="Text content of the message")
    citations: List[CitationItem] = Field(default_factory=list, description="Citations attached to message")
    created_at: str = Field(description="ISO timestamp of creation")


class ChatHistoryResponse(BaseModel):
    """Complete message history for a conversation session."""

    conversation_id: str = Field(description="UUID of the conversation")
    document_id: Optional[str] = Field(default=None, description="Attached document ID scope")
    total_messages: int = Field(description="Total message count in this conversation")
    messages: List[ChatMessageItem] = Field(default_factory=list, description="Chronological message history")


class ChatDeleteResponse(BaseModel):
    """Response returned upon conversation deletion."""

    conversation_id: str = Field(description="UUID of deleted conversation")
    deleted: bool = Field(description="Whether the conversation was successfully deleted")
    message: str = Field(description="Status confirmation message")
