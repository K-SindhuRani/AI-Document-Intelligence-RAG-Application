"""Semantic Search Schemas.

Defines Pydantic models for vector search queries and retrieved chunk results.
"""

from typing import List, Optional
from pydantic import BaseModel, Field


class SearchRequest(BaseModel):
    """Payload schema for semantic search queries."""

    query: str = Field(
        ...,
        min_length=1,
        max_length=4000,
        description="Natural language query or question to search across indexed documents",
    )
    document_id: Optional[str] = Field(
        default=None,
        description="Optional document UUID filter to restrict search to a single document",
    )
    top_k: int = Field(
        default=5,
        ge=1,
        le=50,
        description="Number of most similar chunks to retrieve",
    )


class SearchResultItem(BaseModel):
    """An individual retrieved chunk matching the semantic query."""

    chunk_id: str = Field(description="Unique identifier of the chunk in ChromaDB")
    document_id: str = Field(description="UUID of the parent document")
    filename: str = Field(description="Original filename of the document")
    page_number: int = Field(description="Page number where the chunk originates")
    chunk_index: int = Field(description="Sequential chunk index within the document")
    text: str = Field(description="Text content of the retrieved chunk")
    distance: float = Field(
        description="Vector distance score from ChromaDB (lower values indicate higher semantic proximity)",
    )


class SearchResponse(BaseModel):
    """Response returned from semantic vector search."""

    query: str = Field(description="Original search query string")
    total_results: int = Field(description="Number of relevant chunks found")
    top_k: int = Field(description="Maximum results requested")
    document_id_filter: Optional[str] = Field(
        default=None,
        description="Document ID filter applied to the search, if any",
    )
    results: List[SearchResultItem] = Field(
        default_factory=list,
        description="Ordered list of nearest chunk matches",
    )
    metric_note: str = Field(
        default="ChromaDB returns metric distances (cosine or L2). Lower values indicate closer semantic proximity.",
        description="Guidance on distance metric interpretation",
    )

