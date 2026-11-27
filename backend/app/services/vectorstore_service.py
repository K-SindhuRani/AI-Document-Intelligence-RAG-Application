"""ChromaDB Vector Store Service.

Provides persistent on-disk vector storage, metadata filtering,
similarity search, controlled re-indexing, and document-level deletion.
Guarantees consistent embedding models and dimensions.
"""

import logging
from pathlib import Path
from typing import Any, Dict, List, Optional
import chromadb
from chromadb.api.models.Collection import Collection

from backend.app.config import get_settings, Settings
from backend.app.schemas.document import DocumentChunk
from backend.app.schemas.search import SearchResultItem

logger = logging.getLogger(__name__)


class VectorStoreError(Exception):
    """Base exception for vector database operations."""

    def __init__(self, message: str, error_code: str = "VECTORSTORE_ERROR", status_code: int = 500):
        super().__init__(message)
        self.message = message
        self.error_code = error_code
        self.status_code = status_code


class VectorStoreService:
    """Encapsulates persistent ChromaDB operations for document chunks."""

    def __init__(
        self,
        settings: Optional[Settings] = None,
        chroma_client: Optional[chromadb.ClientAPI] = None,
    ):
        self.settings = settings or get_settings()
        self.persist_directory: Path = self.settings.chroma_persist_directory
        self.collection_name: str = self.settings.chroma_collection_name

        # Ensure persist directory exists
        self.persist_directory.mkdir(parents=True, exist_ok=True)

        if chroma_client is not None:
            self.client = chroma_client
        else:
            self.client = chromadb.PersistentClient(path=str(self.persist_directory))

        self.collection: Collection = self._init_collection()

    def _init_collection(self) -> Collection:
        """Initialize or retrieve the document chunks collection.

        Configures cosine distance metric and attaches model metadata.
        """
        metadata = {
            "hnsw:space": "cosine",
            "embedding_model": self.settings.gemini_embedding_model,
            "embedding_dimension": self.settings.embedding_dimension,
        }
        return self.client.get_or_create_collection(
            name=self.collection_name,
            metadata=metadata,
        )

    def verify_collection_compatibility(self) -> None:
        """Verify that existing collection metadata matches currently configured model and dimension."""
        coll_metadata = self.collection.metadata or {}
        coll_model = coll_metadata.get("embedding_model")
        coll_dim = coll_metadata.get("embedding_dimension")

        if coll_model and coll_model != self.settings.gemini_embedding_model:
            logger.warning(
                "Collection model mismatch: stored '%s', configured '%s'. Full reindexing required.",
                coll_model,
                self.settings.gemini_embedding_model,
            )

        if coll_dim and int(coll_dim) != self.settings.embedding_dimension:
            logger.warning(
                "Collection dimension mismatch: stored %s, configured %s. Full reindexing required.",
                coll_dim,
                self.settings.embedding_dimension,
            )

    def index_document_chunks(
        self,
        document_id: str,
        chunks: List[DocumentChunk],
        embeddings: List[List[float]],
    ) -> int:
        """Store or reindex document chunks and vector embeddings in ChromaDB.

        Performs a controlled reindexing: any existing chunks for this document_id
        are safely deleted first, preventing duplicate records.

        Args:
            document_id: Unique UUID of the document.
            chunks: List of DocumentChunk instances.
            embeddings: Corresponding vector embeddings from Gemini.

        Returns:
            Number of chunks successfully indexed.

        Raises:
            VectorStoreError: If counts mismatch or ChromaDB operation fails.
        """
        if len(chunks) != len(embeddings):
            raise VectorStoreError(
                message=f"Chunk count ({len(chunks)}) does not match embeddings count ({len(embeddings)}).",
                error_code="INDEXING_PAYLOAD_MISMATCH",
                status_code=400,
            )

        if not chunks:
            return 0

        # Step 1: Controlled reindexing - remove any existing records for this document
        self.delete_document_vectors(document_id)

        # Step 2: Prepare payload for ChromaDB
        ids: List[str] = []
        documents: List[str] = []
        metadatas: List[Dict[str, Any]] = []

        for chunk in chunks:
            ids.append(chunk.chunk_id)
            documents.append(chunk.text)
            metadatas.append({
                "document_id": chunk.metadata.document_id,
                "original_filename": chunk.metadata.original_filename,
                "page_number": int(chunk.metadata.page_number),
                "chunk_index": int(chunk.metadata.chunk_index),
                "total_chunks": int(chunk.metadata.total_chunks),
                "char_count": int(chunk.metadata.char_count),
                "embedding_model": self.settings.gemini_embedding_model,
            })

        try:
            self.collection.add(
                ids=ids,
                embeddings=embeddings,
                documents=documents,
                metadatas=metadatas,
            )
            logger.info("Indexed %d chunks into ChromaDB for document %s", len(ids), document_id)
            return len(ids)
        except Exception as exc:
            logger.error("Failed to index chunks into ChromaDB: %s", exc, exc_info=True)
            raise VectorStoreError(
                message=f"ChromaDB indexing error: {str(exc)}",
                error_code="STORAGE_INDEX_ERROR",
                status_code=500,
            )

    def search_similar_chunks(
        self,
        query_embedding: List[float],
        top_k: int = 5,
        document_id: Optional[str] = None,
    ) -> List[SearchResultItem]:
        """Perform semantic similarity search against indexed document chunks.

        Args:
            query_embedding: Dense vector representation of user query.
            top_k: Maximum number of nearest matches to return.
            document_id: Optional UUID filter to limit search to a single document.

        Returns:
            Ordered list of SearchResultItem objects with distance scores.
        """
        where_filter: Optional[Dict[str, Any]] = None
        if document_id and document_id.strip():
            where_filter = {"document_id": document_id.strip()}

        count = self.collection.count()
        if count == 0:
            return []

        # Bound top_k to available items
        effective_k = min(top_k, count)

        try:
            results = self.collection.query(
                query_embeddings=[query_embedding],
                n_results=effective_k,
                where=where_filter,
                include=["documents", "metadatas", "distances"],
            )
        except Exception as exc:
            logger.error("Error executing vector search in ChromaDB: %s", exc, exc_info=True)
            raise VectorStoreError(
                message=f"ChromaDB search execution error: {str(exc)}",
                error_code="SEARCH_EXECUTION_ERROR",
                status_code=500,
            )

        items: List[SearchResultItem] = []

        ids_list = results.get("ids", [[]])[0]
        docs_list = results.get("documents", [[]])[0]
        metas_list = results.get("metadatas", [[]])[0]
        dists_list = results.get("distances", [[]])[0]

        for idx, chunk_id in enumerate(ids_list):
            meta = metas_list[idx] if idx < len(metas_list) else {}
            doc_text = docs_list[idx] if idx < len(docs_list) else ""
            dist = dists_list[idx] if idx < len(dists_list) else 0.0

            items.append(
                SearchResultItem(
                    chunk_id=chunk_id,
                    document_id=str(meta.get("document_id", "")),
                    filename=str(meta.get("original_filename", "unknown.pdf")),
                    page_number=int(meta.get("page_number", 1)),
                    chunk_index=int(meta.get("chunk_index", 0)),
                    text=doc_text,
                    distance=round(float(dist), 6),
                )
            )

        return items

    def get_document_index_status(self, document_id: str) -> Dict[str, Any]:
        """Check whether chunks for a document exist in ChromaDB and return details."""
        try:
            results = self.collection.get(
                where={"document_id": document_id.strip()},
                include=["metadatas"],
            )
            ids = results.get("ids", [])
            is_indexed = len(ids) > 0
            filename: Optional[str] = None
            embedding_model: Optional[str] = None

            if is_indexed:
                metas = results.get("metadatas", [])
                if metas and len(metas) > 0:
                    filename = metas[0].get("original_filename")
                    embedding_model = metas[0].get("embedding_model")

            return {
                "document_id": document_id,
                "is_indexed": is_indexed,
                "indexed_chunks": len(ids),
                "filename": filename,
                "embedding_model": embedding_model,
            }
        except Exception as exc:
            logger.error("Error retrieving document status from ChromaDB: %s", exc)
            return {
                "document_id": document_id,
                "is_indexed": False,
                "indexed_chunks": 0,
                "filename": None,
                "embedding_model": None,
            }

    def delete_document_vectors(self, document_id: str) -> int:
        """Delete all chunk vectors for a specific document.

        Guarantees other documents in the collection are untouched.

        Args:
            document_id: UUID of document to remove.

        Returns:
            Number of deleted chunks.
        """
        clean_id = document_id.strip()
        status = self.get_document_index_status(clean_id)
        count_to_delete = status.get("indexed_chunks", 0)

        if count_to_delete == 0:
            return 0

        try:
            self.collection.delete(where={"document_id": clean_id})
            logger.info("Deleted %d chunks from ChromaDB for document %s", count_to_delete, clean_id)
            return count_to_delete
        except Exception as exc:
            logger.error("Failed to delete document %s from ChromaDB: %s", clean_id, exc)
            raise VectorStoreError(
                message=f"Failed to delete document from vector database: {str(exc)}",
                error_code="STORAGE_DELETE_ERROR",
                status_code=500,
            )

    def total_chunks_count(self) -> int:
        """Total chunks currently stored across all documents."""
        return self.collection.count()


def get_vectorstore_service() -> VectorStoreService:
    """Dependency injection provider for VectorStoreService."""
    return VectorStoreService()

