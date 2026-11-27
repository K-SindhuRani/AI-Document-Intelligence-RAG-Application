"""Document Management and Ingestion Routes.

Provides endpoints for uploading and chunking PDF documents.
"""

from datetime import datetime, timezone
import logging
from typing import Any, Dict, List, Optional
from fastapi import APIRouter, Depends, File, HTTPException, Path as FastApiPath, Query, UploadFile, status

from backend.app.rag.document_loader import DocumentLoaderError
from backend.app.schemas.document import (
    DocumentUploadResponse,
    DocumentIndexResponse,
    DocumentIndexStatusResponse,
    DocumentDeleteIndexResponse,
)
from backend.app.schemas.rag import (
    DocumentAskRequest,
    RAGQueryResponse,
)
from backend.app.services.document_service import (
    DocumentService,
    DocumentServiceError,
    get_document_service,
)
from backend.app.services.embedding_service import (
    GeminiEmbeddingService,
    GeminiEmbeddingError,
    get_embedding_service,
)
from backend.app.services.gemini_service import GeminiNotConfiguredError, GeminiServiceError
from backend.app.services.vectorstore_service import (
    VectorStoreService,
    VectorStoreError,
    get_vectorstore_service,
)
from backend.app.services.rag_service import (
    RAGService,
    RAGServiceError,
    DocumentNotIndexedError,
    get_rag_service,
)

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/documents", tags=["Documents"])


@router.post(
    "/upload",
    response_model=DocumentUploadResponse,
    status_code=status.HTTP_201_CREATED,
    summary="Upload and process a PDF document",
    description=(
        "Uploads a PDF file, validates formatting, extracts page-by-page text using PyPDF, "
        "cleans whitespace, splits text into overlapping chunks, and attaches citation metadata."
    ),
    responses={
        201: {"description": "Document successfully uploaded and chunked"},
        400: {"description": "Bad Request - Invalid file type, corrupted PDF, or empty file"},
        413: {"description": "Payload Too Large - File exceeds 10 MB limit"},
        422: {"description": "Unprocessable Entity - Encrypted or password-protected PDF"},
        500: {"description": "Internal Server Error - Failed to persist or process file"},
    },
)
async def upload_document(
    file: UploadFile = File(..., description="PDF document file to upload (max 10 MB)"),
    document_service: DocumentService = Depends(get_document_service),
) -> DocumentUploadResponse:
    """Upload, extract, clean, and chunk a PDF document."""
    try:
        response, _ = await document_service.process_pdf_upload(file=file)
        return response
    except (DocumentServiceError, DocumentLoaderError) as exc:
        logger.warning("Document processing error [%s]: %s", exc.error_code, exc.message)
        raise HTTPException(
            status_code=exc.status_code,
            detail={
                "error": exc.error_code,
                "message": exc.message,
            },
        )
    except Exception as exc:
        logger.error("Unexpected error during document upload: %s", exc, exc_info=True)
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail={
                "error": "INTERNAL_PROCESSING_ERROR",
                "message": "An unexpected server error occurred while processing the PDF.",
            },
        )


@router.post(
    "/{document_id}/index",
    response_model=DocumentIndexResponse,
    summary="Embed and index an uploaded document into ChromaDB",
    description=(
        "Loads the previously uploaded PDF from disk, extracts and chunks text, "
        "generates dense embeddings using Gemini, and indexes vectors into ChromaDB."
    ),
    responses={
        200: {"description": "Document successfully indexed"},
        404: {"description": "Document not found in storage"},
        503: {"description": "Gemini API key not configured"},
        500: {"description": "Embedding or ChromaDB failure"},
    },
)
async def index_document(
    document_id: str = FastApiPath(..., description="UUID of the uploaded document to index"),
    document_service: DocumentService = Depends(get_document_service),
    embedding_service: GeminiEmbeddingService = Depends(get_embedding_service),
    vectorstore_service: VectorStoreService = Depends(get_vectorstore_service),
) -> DocumentIndexResponse:
    """Index an uploaded PDF document into the ChromaDB vector database."""
    try:
        return await document_service.index_document(
            document_id=document_id,
            embedding_service=embedding_service,
            vectorstore_service=vectorstore_service,
        )
    except GeminiNotConfiguredError as exc:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail={
                "error": exc.error_code,
                "message": exc.message,
            },
        )
    except (DocumentServiceError, DocumentLoaderError, GeminiEmbeddingError, VectorStoreError) as exc:
        logger.warning("Indexing error [%s]: %s", exc.error_code, exc.message)
        raise HTTPException(
            status_code=exc.status_code,
            detail={
                "error": exc.error_code,
                "message": exc.message,
            },
        )
    except Exception as exc:
        logger.error("Unexpected error during document indexing: %s", exc, exc_info=True)
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail={
                "error": "INDEXING_FAILURE",
                "message": "An unexpected internal error occurred while indexing document.",
            },
        )


@router.get(
    "/{document_id}/index-status",
    response_model=DocumentIndexStatusResponse,
    summary="Check document indexing status in ChromaDB",
    description="Returns whether chunks for this document are currently indexed in ChromaDB.",
)
async def get_document_index_status(
    document_id: str = FastApiPath(..., description="UUID of document to inspect"),
    vectorstore_service: VectorStoreService = Depends(get_vectorstore_service),
) -> DocumentIndexStatusResponse:
    """Check if document chunks exist in ChromaDB."""
    status_data = vectorstore_service.get_document_index_status(document_id)
    return DocumentIndexStatusResponse(**status_data)


@router.delete(
    "/{document_id}/index",
    response_model=DocumentDeleteIndexResponse,
    summary="Delete document vectors from ChromaDB",
    description="Deletes all indexed chunk vectors for this document from ChromaDB without touching other documents.",
)
async def delete_document_index(
    document_id: str = FastApiPath(..., description="UUID of document whose index to remove"),
    vectorstore_service: VectorStoreService = Depends(get_vectorstore_service),
) -> DocumentDeleteIndexResponse:
    """Remove a document's vector chunks from ChromaDB."""
    try:
        deleted_count = vectorstore_service.delete_document_vectors(document_id)
        if deleted_count == 0:
            return DocumentDeleteIndexResponse(
                document_id=document_id,
                deleted_chunks=0,
                status="not_found",
                message=f"No indexed vectors found for document '{document_id}'.",
            )
        return DocumentDeleteIndexResponse(
            document_id=document_id,
            deleted_chunks=deleted_count,
            status="deleted",
            message=f"Successfully deleted {deleted_count} chunk vector(s) for document '{document_id}'.",
        )
    except VectorStoreError as exc:
        raise HTTPException(
            status_code=exc.status_code,
            detail={"error": exc.error_code, "message": exc.message},
        )


@router.post(
    "/{document_id}/ask",
    response_model=RAGQueryResponse,
    status_code=status.HTTP_200_OK,
    summary="Ask a grounded question about a specific document",
    description=(
        "Retrieves relevant chunks from the specified document in ChromaDB, constructs a "
        "strict grounding prompt, and synthesizes an answer using Google Gemini with exact page citations."
    ),
    responses={
        200: {"description": "Grounded answer synthesized with source citations"},
        400: {"description": "Bad Request - Empty question or invalid parameters"},
        404: {"description": "Not Found - Document is not indexed"},
        429: {"description": "Too Many Requests - Gemini API rate limit or quota exceeded"},
        503: {"description": "Service Unavailable - Gemini API key not configured"},
        500: {"description": "Internal Server Error - Synthesis or retrieval failure"},
    },
)
async def ask_document_question(
    document_id: str = FastApiPath(..., description="UUID of the document to query"),
    request: DocumentAskRequest = ...,
    rag_service: RAGService = Depends(get_rag_service),
) -> RAGQueryResponse:
    """Answer a question scoped to a specific indexed document."""
    try:
        return await rag_service.answer_question(
            question=request.question,
            document_id=document_id,
            top_k=request.top_k,
            temperature=request.temperature,
        )
    except GeminiNotConfiguredError as exc:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail={"error": exc.error_code, "message": exc.message},
        )
    except DocumentNotIndexedError as exc:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail={"error": exc.error_code, "message": exc.message},
        )
    except (RAGServiceError, GeminiServiceError) as exc:
        logger.warning("RAG document query error [%s]: %s", exc.error_code, exc.message)
        raise HTTPException(
            status_code=exc.status_code,
            detail={"error": exc.error_code, "message": exc.message},
        )
    except Exception as exc:
        logger.error("Unexpected error in document ask endpoint: %s", exc, exc_info=True)
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail={
                "error": "DOCUMENT_RAG_ERROR",
                "message": "An unexpected error occurred while querying the document.",
            },
        )


@router.get(
    "",
    summary="List all uploaded documents and their index status",
    description="Returns all uploaded PDF documents stored on disk along with ChromaDB index status, sorted and searchable.",
)
async def list_documents(
    search: Optional[str] = Query(default=None, description="Optional case-insensitive filename search filter"),
    document_service: DocumentService = Depends(get_document_service),
    vectorstore_service: VectorStoreService = Depends(get_vectorstore_service),
) -> List[Dict[str, Any]]:
    """List uploaded PDFs and their indexing status, prioritized by status and recent upload."""
    upload_dir = document_service.settings.upload_dir
    if not upload_dir.exists():
        return []

    docs: List[Dict[str, Any]] = []
    clean_search = search.strip().lower() if search and search.strip() else None

    for file_path in upload_dir.glob("*.pdf"):
        name = file_path.name
        # format: {document_id}_{safe_filename}
        parts = name.split("_", 1)
        if len(parts) == 2:
            doc_id, orig_filename = parts[0], parts[1]
        else:
            doc_id = file_path.stem
            orig_filename = name

        # Filter by filename or ID if search query provided
        if clean_search and clean_search not in orig_filename.lower() and clean_search not in doc_id.lower():
            continue

        meta = document_service.get_document_metadata(doc_id)
        status_info = vectorstore_service.get_document_index_status(doc_id)
        stat = file_path.stat()

        is_indexed = status_info.get("is_indexed", False)
        indexed_chunks = status_info.get("indexed_chunks", 0)

        # Determine accurate status
        if is_indexed:
            doc_status = "indexed"
        elif meta and meta.get("indexing_status") == "indexing_failed":
            doc_status = "indexing_failed"
        elif meta and (meta.get("extraction_status") == "no_text_ocr_required" or meta.get("total_chunks") == 0):
            doc_status = "ocr_required"
        else:
            doc_status = "ready_to_index"

        total_pages = meta.get("total_pages") if meta else 1
        total_chunks = meta.get("total_chunks") if meta else (indexed_chunks if is_indexed else 0)

        uploaded_at = (
            meta.get("uploaded_at")
            if (meta and meta.get("uploaded_at"))
            else datetime.fromtimestamp(stat.st_mtime, tz=timezone.utc).isoformat()
        )
        created_at = (
            float(meta.get("created_at"))
            if (meta and meta.get("created_at"))
            else float(stat.st_mtime)
        )

        docs.append({
            "id": doc_id,
            "document_id": doc_id,
            "filename": orig_filename,
            "file_size": stat.st_size,
            "file_size_bytes": stat.st_size,
            "total_pages": total_pages,
            "total_chunks": total_chunks,
            "indexed_chunks": indexed_chunks,
            "is_indexed": is_indexed,
            "status": doc_status,
            "uploaded_at": uploaded_at,
            "created_at": created_at,
            "indexing_error": meta.get("indexing_error") if meta else None,
        })

    # Sort priority:
    # 1. Indexed documents (0)
    # 2. Recently uploaded but not yet indexed documents (1)
    # 3. Documents with indexing failures (2)
    # 4. Documents that require OCR or additional processing (3)
    # Within each group, sort by most recent upload first (created_at descending)
    priority_map = {
        "indexed": 0,
        "ready_to_index": 1,
        "indexing_failed": 2,
        "ocr_required": 3,
    }

    docs.sort(key=lambda d: (priority_map.get(d["status"], 4), -d["created_at"]))
    return docs


@router.get(
    "/{document_id}/chunks",
    summary="Get all chunks for a document",
    description="Returns all chunk text and metadata for an indexed document from ChromaDB.",
)
async def get_document_chunks(
    document_id: str = FastApiPath(..., description="Document ID to fetch chunks for"),
    vectorstore_service: VectorStoreService = Depends(get_vectorstore_service),
) -> List[Dict[str, Any]]:
    """Fetch all chunk texts and page numbers for a document."""
    try:
        results = vectorstore_service.collection.get(
            where={"document_id": document_id.strip()},
            include=["documents", "metadatas"],
        )
        ids = results.get("ids", [])
        docs = results.get("documents", [])
        metas = results.get("metadatas", [])
        chunks: List[Dict[str, Any]] = []
        for i, cid in enumerate(ids):
            m = metas[i] if i < len(metas) else {}
            t = docs[i] if i < len(docs) else ""
            chunks.append({
                "id": cid,
                "chunk_id": cid,
                "document_id": document_id,
                "chunk_index": m.get("chunk_index", i),
                "page": m.get("page_number", 1),
                "page_number": m.get("page_number", 1),
                "text": t,
                "content": t,
            })
        chunks.sort(key=lambda c: (c["page_number"], c["chunk_index"]))
        return chunks
    except Exception as exc:
        logger.error("Failed to fetch chunks for document %s: %s", document_id, exc)
        return []



