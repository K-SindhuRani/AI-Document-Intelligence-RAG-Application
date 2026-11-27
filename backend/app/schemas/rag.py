"""RAG Schemas.

Defines request and response schemas for Retrieval-Augmented Generation (RAG)
question-answering and source attribution.
"""

from typing import List, Optional
from pydantic import BaseModel, Field


class RAGQueryRequest(BaseModel):
    """Payload schema for asking a question across indexed documents."""

    question: str = Field(
        ...,
        min_length=1,
        max_length=4000,
        description="Natural language question to answer using indexed document context",
    )
    document_id: Optional[str] = Field(
        default=None,
        description="Optional document UUID filter to restrict Q&A to a specific document",
    )
    top_k: int = Field(
        default=5,
        ge=1,
        le=20,
        description="Number of relevant document chunks to retrieve for context",
    )
    temperature: float = Field(
        default=0.2,
        ge=0.0,
        le=1.0,
        description="Sampling temperature for synthesis (lower values ensure strictly factual, grounded output)",
    )


class DocumentAskRequest(BaseModel):
    """Payload schema for asking a question about a specific document."""

    question: str = Field(
        ...,
        min_length=1,
        max_length=4000,
        description="Natural language question to answer regarding the target document",
    )
    top_k: int = Field(
        default=5,
        ge=1,
        le=20,
        description="Number of relevant document chunks to retrieve for context",
    )
    temperature: float = Field(
        default=0.2,
        ge=0.0,
        le=1.0,
        description="Sampling temperature for synthesis (lower values ensure factual grounded answers)",
    )


class CitationItem(BaseModel):
    """Structured attribution citation for a retrieved document chunk."""

    chunk_id: str = Field(description="Unique identifier of the chunk in ChromaDB")
    document_id: str = Field(description="UUID of the parent document")
    filename: str = Field(description="Original filename of the source document")
    page_number: int = Field(description="Page number where the chunk originates")
    chunk_index: int = Field(description="Sequential chunk index within the document")
    snippet: str = Field(description="Snippet or full text of the referenced chunk")
    distance: float = Field(
        description="Cosine distance from ChromaDB (lower indicates higher semantic relevance)",
    )


class RAGQueryResponse(BaseModel):
    """Response returned from grounded RAG question answering."""

    question: str = Field(description="Original question asked by the user")
    answer: str = Field(description="Synthesized answer strictly grounded in retrieved document evidence")
    document_id: Optional[str] = Field(
        default=None,
        description="Document ID filter applied to the query, if any",
    )
    model: str = Field(description="Gemini generative model used for answer synthesis")
    grounded: bool = Field(
        default=True,
        description="Whether the answer was synthesized from grounded retrieved chunks",
    )
    total_sources: int = Field(description="Total number of citations used as context")
    citations: List[CitationItem] = Field(
        default_factory=list,
        description="Attributed source citations with page numbers and text snippets",
    )
    processing_time_seconds: Optional[float] = Field(
        default=None,
        description="Total RAG query execution time in seconds",
    )

