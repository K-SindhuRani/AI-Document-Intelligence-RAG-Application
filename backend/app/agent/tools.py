"""Controlled Agent Tools for LangGraph Document Research.

Encapsulates validated, sandboxed retrieval and inspection tools.
Zero unrestricted shell, filesystem, or database access.
"""

import logging
from typing import Any, Dict, List, Optional
from fastapi import Depends
from pydantic import BaseModel, Field

from backend.app.schemas.search import SearchResultItem
from backend.app.services.document_service import DocumentService, get_document_service
from backend.app.services.embedding_service import GeminiEmbeddingService, get_embedding_service
from backend.app.services.vectorstore_service import VectorStoreService, get_vectorstore_service

logger = logging.getLogger(__name__)


class SearchDocumentsInput(BaseModel):
    """Input payload for searching indexed document chunks."""

    query: str = Field(..., min_length=1, max_length=2000, description="Natural language search query")
    document_id: Optional[str] = Field(default=None, description="Optional document UUID filter")
    top_k: int = Field(default=5, ge=1, le=20, description="Maximum number of relevant chunks to retrieve")


class GetDocumentInfoInput(BaseModel):
    """Input payload for retrieving document metadata."""

    document_id: str = Field(..., min_length=1, description="UUID of the target document")


class RetrievePageContextInput(BaseModel):
    """Input payload for retrieving chunks of a specific document page."""

    document_id: str = Field(..., min_length=1, description="UUID of the target document")
    page_number: int = Field(..., ge=1, description="Target page number to inspect")


class DocumentAgentTools:
    """Provides controlled, structured tools for agent graph execution."""

    def __init__(
        self,
        embedding_service: Optional[GeminiEmbeddingService] = None,
        vectorstore_service: Optional[VectorStoreService] = None,
        document_service: Optional[DocumentService] = None,
    ):
        self.embedding_service = embedding_service or get_embedding_service()
        self.vectorstore_service = vectorstore_service or get_vectorstore_service()
        self.document_service = document_service or get_document_service()

    def total_chunks_count(self) -> int:
        """Return total chunks currently indexed in vector store."""
        return self.vectorstore_service.total_chunks_count()

    def search_documents(
        self,
        query: str,
        document_id: Optional[str] = None,
        top_k: int = 5,
    ) -> List[SearchResultItem]:
        """Search indexed document chunks in ChromaDB by semantic similarity."""
        clean_q = query.strip()
        if not clean_q:
            return []

        query_vec = self.embedding_service.embed_query(clean_q)
        return self.vectorstore_service.search_similar_chunks(
            query_embedding=query_vec,
            top_k=top_k,
            document_id=document_id.strip() if document_id else None,
        )

    def get_document_information(self, document_id: str) -> Dict[str, Any]:
        """Retrieve indexing and storage metadata for an uploaded document."""
        clean_id = document_id.strip()
        status_info = self.vectorstore_service.get_document_index_status(clean_id)
        doc_path = self.document_service.find_document_path(clean_id)

        file_exists = doc_path is not None and doc_path.exists()
        file_size_bytes = doc_path.stat().st_size if file_exists else 0

        return {
            "document_id": clean_id,
            "is_indexed": status_info.get("is_indexed", False),
            "indexed_chunks": status_info.get("indexed_chunks", 0),
            "filename": status_info.get("filename") or (doc_path.name if file_exists else None),
            "embedding_model": status_info.get("embedding_model"),
            "file_on_disk": file_exists,
            "file_size_bytes": file_size_bytes,
        }

    def retrieve_page_context(
        self,
        document_id: str,
        page_number: int,
    ) -> List[SearchResultItem]:
        """Retrieve all indexed chunks belonging to a specific document page."""
        clean_id = document_id.strip()
        try:
            results = self.vectorstore_service.collection.get(
                where={"document_id": clean_id},
                include=["documents", "metadatas"],
            )
        except Exception as exc:
            logger.error("Error retrieving page context for %s page %d: %s", clean_id, page_number, exc)
            return []

        ids = results.get("ids", [])
        docs = results.get("documents", [])
        metas = results.get("metadatas", [])

        page_chunks: List[SearchResultItem] = []
        for i, chunk_id in enumerate(ids):
            meta = metas[i] if i < len(metas) else {}
            if int(meta.get("page_number", -1)) == int(page_number):
                page_chunks.append(
                    SearchResultItem(
                        chunk_id=chunk_id,
                        document_id=clean_id,
                        filename=str(meta.get("original_filename", "unknown.pdf")),
                        page_number=int(meta.get("page_number", page_number)),
                        chunk_index=int(meta.get("chunk_index", 0)),
                        text=docs[i] if i < len(docs) else "",
                        distance=0.0,  # Exact page match
                    )
                )

        # Sort by chunk_index
        page_chunks.sort(key=lambda c: c.chunk_index)
        return page_chunks


def get_agent_tools(
    embedding_service: GeminiEmbeddingService = Depends(get_embedding_service),
    vectorstore_service: VectorStoreService = Depends(get_vectorstore_service),
    document_service: DocumentService = Depends(get_document_service),
) -> DocumentAgentTools:
    """Dependency injection provider for DocumentAgentTools."""
    emb = embedding_service if isinstance(embedding_service, GeminiEmbeddingService) else get_embedding_service()
    vs = vectorstore_service if isinstance(vectorstore_service, VectorStoreService) else get_vectorstore_service()
    ds = document_service if isinstance(document_service, DocumentService) else get_document_service()
    return DocumentAgentTools(
        embedding_service=emb,
        vectorstore_service=vs,
        document_service=ds,
    )
