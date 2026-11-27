"""Document and Chunking Schemas.

Defines Pydantic models for document upload payloads, extracted chunks,
metadata, and API responses.
"""

from typing import Any, Dict, List, Optional
from pydantic import BaseModel, Field


class ChunkMetadata(BaseModel):
    """Metadata associated with an individual text chunk."""

    document_id: str = Field(description="Unique UUID of the parent document")
    original_filename: str = Field(description="Original uploaded filename")
    page_number: int = Field(description="1-based page number where the chunk originated")
    chunk_index: int = Field(description="Global sequential index of this chunk across the document")
    total_chunks: int = Field(description="Total chunks generated for the entire document")
    char_count: int = Field(description="Character count of this chunk's text")


class DocumentChunk(BaseModel):
    """Full representation of a document chunk ready for embedding and indexing."""

    chunk_id: str = Field(description="Deterministic chunk ID (e.g., '{document_id}_chunk_{index}')")
    text: str = Field(description="Cleaned text content of the chunk")
    metadata: ChunkMetadata = Field(description="Traceable metadata for RAG citations")


class ChunkPreview(BaseModel):
    """Compact preview of a chunk returned in the upload response."""

    chunk_index: int = Field(description="Global chunk index")
    page_number: int = Field(description="Originating page number")
    char_count: int = Field(description="Character count")
    preview_text: str = Field(description="First 200 characters of the chunk followed by ellipsis")


class DocumentUploadResponse(BaseModel):
    """Response returned upon successful upload and processing of a PDF."""

    document_id: str = Field(description="Unique UUID assigned to the document")
    filename: str = Field(description="Safe filename of the uploaded document")
    file_size_bytes: int = Field(description="Size of the uploaded PDF file in bytes")
    total_pages: int = Field(description="Total number of pages in the PDF")
    total_chunks: int = Field(description="Total number of semantic chunks produced")
    extraction_status: str = Field(
        description="Status flag: 'success' or 'no_text_ocr_required'"
    )
    message: str = Field(description="Human-readable processing summary or notice")
    chunk_previews: List[ChunkPreview] = Field(
        default_factory=list,
        description="Sample preview of initial chunks (up to 5)",
    )
    metadata: Dict[str, Any] = Field(
        default_factory=dict,
        description="Diagnostic and processing configuration metadata",
    )


class DocumentIndexResponse(BaseModel):
    """Response returned upon successfully embedding and indexing a document into ChromaDB."""

    document_id: str = Field(description="Unique UUID of the document")
    filename: str = Field(description="Filename of the indexed document")
    embedding_model: str = Field(description="Gemini model used for vector generation")
    embedding_dimensions: int = Field(description="Dimensionality of the vector embeddings")
    indexed_chunks: int = Field(description="Number of chunks successfully embedded and stored")
    indexing_status: str = Field(description="Status flag: 'indexed' or 'no_chunks_to_index'")
    processing_time_seconds: float = Field(description="Elapsed execution time for embedding and indexing")


class DocumentIndexStatusResponse(BaseModel):
    """Status indicating whether a document currently exists in the vector store."""

    document_id: str = Field(description="Unique UUID of the document")
    is_indexed: bool = Field(description="Whether chunks for this document are present in ChromaDB")
    indexed_chunks: int = Field(description="Number of chunks stored in ChromaDB for this document")
    filename: Optional[str] = Field(default=None, description="Filename from chunk metadata if indexed")
    embedding_model: Optional[str] = Field(default=None, description="Model recorded during indexing")


class DocumentDeleteIndexResponse(BaseModel):
    """Response returned upon deleting a document's vectors from ChromaDB."""

    document_id: str = Field(description="Unique UUID of the document")
    deleted_chunks: int = Field(description="Number of chunks deleted from ChromaDB")
    status: str = Field(description="Status flag: 'deleted' or 'not_found'")
    message: str = Field(description="Human-readable summary of the deletion outcome")

