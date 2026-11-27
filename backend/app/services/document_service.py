"""Document Processing Service.

Coordinates PDF upload validation, safe storage, text extraction,
cleaning, chunking, and metadata generation.
"""

from io import BytesIO
import json
import logging
from pathlib import Path
import re
import time
from datetime import datetime, timezone
from typing import TYPE_CHECKING, Any, Dict, List, Optional, Tuple
import uuid

from fastapi import UploadFile

from backend.app.config import get_settings, Settings
from backend.app.rag.document_loader import (
    PDFDocumentLoader,
    DocumentLoaderError,
    CorruptedPDFError,
    EmptyPDFError,
    PasswordProtectedPDFError,
)
from backend.app.rag.text_splitter import DocumentTextSplitter
from backend.app.schemas.document import (
    ChunkPreview,
    DocumentChunk,
    DocumentUploadResponse,
    DocumentIndexResponse,
)

if TYPE_CHECKING:
    from backend.app.services.embedding_service import GeminiEmbeddingService
    from backend.app.services.vectorstore_service import VectorStoreService

logger = logging.getLogger(__name__)


class DocumentServiceError(Exception):
    """Base exception for document service operations."""

    def __init__(self, message: str, error_code: str = "DOCUMENT_ERROR", status_code: int = 400):
        super().__init__(message)
        self.message = message
        self.error_code = error_code
        self.status_code = status_code


class FileTooLargeError(DocumentServiceError):
    """Raised when uploaded file exceeds the maximum allowed size."""

    def __init__(self, size_bytes: int, max_bytes: int):
        max_mb = max_bytes / (1024 * 1024)
        curr_mb = size_bytes / (1024 * 1024)
        super().__init__(
            message=f"Uploaded file ({curr_mb:.2f} MB) exceeds maximum allowed size of {max_mb:.2f} MB.",
            error_code="FILE_TOO_LARGE",
            status_code=413,
        )


class InvalidFileTypeError(DocumentServiceError):
    """Raised when the uploaded file is not a valid PDF."""

    def __init__(self, filename: str):
        super().__init__(
            message=f"Invalid file type for '{filename}'. Only PDF documents (.pdf) are supported.",
            error_code="INVALID_FILE_TYPE",
            status_code=400,
        )


class DocumentNotFoundError(DocumentServiceError):
    """Raised when a requested document ID does not match any uploaded file on disk."""

    def __init__(self, document_id: str):
        super().__init__(
            message=f"Document with ID '{document_id}' not found in upload repository.",
            error_code="DOCUMENT_NOT_FOUND",
            status_code=404,
        )


class DocumentService:
    """Service handling PDF document lifecycle from upload to chunking."""

    def __init__(self, settings: Optional[Settings] = None):
        self.settings = settings or get_settings()
        self.splitter = DocumentTextSplitter(
            chunk_size=self.settings.chunk_size,
            chunk_overlap=self.settings.chunk_overlap,
        )
        # Ensure upload directory exists
        self.settings.upload_dir.mkdir(parents=True, exist_ok=True)

    @staticmethod
    def sanitize_filename(filename: Optional[str]) -> str:
        """Sanitize filename to prevent directory traversal and remove problematic characters."""
        if not filename:
            return "document.pdf"

        # Extract only the base name (prevents ../ and absolute path traversal)
        base = Path(filename).name

        # Strip null bytes and non-printable characters
        base = re.sub(r"[\x00-\x1f\x7f]", "", base)

        # Replace characters that are dangerous across OS filesystems
        base = re.sub(r'[\\/:*?"<>|]', "_", base).strip(" .")

        if not base.lower().endswith(".pdf"):
            base = f"{base}.pdf"

        return base or "document.pdf"

    async def process_pdf_upload(
        self,
        file: UploadFile,
    ) -> Tuple[DocumentUploadResponse, List[DocumentChunk]]:
        """Validate, persist, extract, and chunk an uploaded PDF file.

        Args:
            file: FastAPI UploadFile received from client.

        Returns:
            Tuple of (DocumentUploadResponse, List[DocumentChunk]).

        Raises:
            InvalidFileTypeError: If file is not a PDF.
            FileTooLargeError: If file exceeds size limit.
            EmptyPDFError: If file has 0 bytes or 0 pages.
            CorruptedPDFError: If file cannot be parsed.
            PasswordProtectedPDFError: If file is password protected.
        """
        raw_filename = file.filename or "unknown.pdf"
        safe_filename = self.sanitize_filename(raw_filename)

        # 1. Validate file extension
        if not raw_filename.lower().endswith(".pdf"):
            raise InvalidFileTypeError(raw_filename)

        # 2. Read file contents into memory with size check
        content = await file.read()
        file_size = len(content)

        if file_size == 0:
            raise EmptyPDFError()

        if file_size > self.settings.max_upload_size_bytes:
            raise FileTooLargeError(
                size_bytes=file_size,
                max_bytes=self.settings.max_upload_size_bytes,
            )

        # 3. Generate unique document ID
        document_id = str(uuid.uuid4())

        # 4. Validate PDF header signature
        PDFDocumentLoader.validate_pdf_stream(content)

        # 5. Save uploaded file to data/uploads/{document_id}_{safe_filename}
        storage_filename = f"{document_id}_{safe_filename}"
        storage_path = self.settings.upload_dir / storage_filename

        try:
            storage_path.write_bytes(content)
            logger.info("Persisted uploaded document to %s", storage_path)
        except Exception as exc:
            logger.error("Failed to write uploaded file to disk: %s", exc)
            raise DocumentServiceError(
                message="Failed to save uploaded file to local storage.",
                error_code="STORAGE_WRITE_ERROR",
                status_code=500,
            )

        # 6. Extract text page-by-page using PyPDF
        total_pages, pages_data = PDFDocumentLoader.load_pdf(BytesIO(content))

        # 7. Split into semantic chunks with metadata
        chunks = self.splitter.split_pages_into_chunks(
            document_id=document_id,
            original_filename=safe_filename,
            pages_data=pages_data,
        )

        total_chunks = len(chunks)

        # 8. Check for scanned / image-only PDFs
        if total_chunks == 0:
            extraction_status = "no_text_ocr_required"
            message = (
                f"PDF was parsed successfully ({total_pages} page(s)), but no extractable text "
                "was found. Scanned or image-only documents require Optical Character Recognition "
                "(OCR), which is not yet supported in Phase 2."
            )
        else:
            extraction_status = "success"
            message = (
                f"Successfully parsed '{safe_filename}' ({total_pages} page(s)) and "
                f"generated {total_chunks} text chunk(s)."
            )

        # 9. Create chunk previews (up to 5 chunks)
        previews: List[ChunkPreview] = []
        for chunk in chunks[:5]:
            snippet = chunk.text[:200] + "..." if len(chunk.text) > 200 else chunk.text
            previews.append(
                ChunkPreview(
                    chunk_index=chunk.metadata.chunk_index,
                    page_number=chunk.metadata.page_number,
                    char_count=chunk.metadata.char_count,
                    preview_text=snippet,
                )
            )

        response = DocumentUploadResponse(
            document_id=document_id,
            filename=safe_filename,
            file_size_bytes=file_size,
            total_pages=total_pages,
            total_chunks=total_chunks,
            extraction_status=extraction_status,
            message=message,
            chunk_previews=previews,
            metadata={
                "storage_filename": storage_filename,
                "chunk_size": self.settings.chunk_size,
                "chunk_overlap": self.settings.chunk_overlap,
                "has_extractable_text": total_chunks > 0,
            },
        )

        # 10. Persist metadata sidecar for instant, accurate listing & status tracking
        meta_payload = {
            "document_id": document_id,
            "id": document_id,
            "filename": safe_filename,
            "file_size": file_size,
            "file_size_bytes": file_size,
            "total_pages": total_pages,
            "total_chunks": total_chunks,
            "indexed_chunks": 0,
            "extraction_status": extraction_status,
            "indexing_status": "ready_to_index" if total_chunks > 0 else "ocr_required",
            "uploaded_at": datetime.now(timezone.utc).isoformat(),
            "created_at": time.time(),
        }
        self.save_document_metadata(document_id, meta_payload)

        return response, chunks

    def save_document_metadata(self, document_id: str, metadata: Dict[str, Any]) -> None:
        """Persist document metadata sidecar JSON to disk."""
        meta_path = self.settings.upload_dir / f"{document_id}.meta.json"
        try:
            meta_path.write_text(json.dumps(metadata, indent=2), encoding="utf-8")
        except Exception as exc:
            logger.warning("Could not persist document metadata sidecar: %s", exc)

    def get_document_metadata(self, document_id: str) -> Optional[Dict[str, Any]]:
        """Retrieve persisted metadata sidecar for a document if available."""
        meta_path = self.settings.upload_dir / f"{document_id}.meta.json"
        if meta_path.exists():
            try:
                return json.loads(meta_path.read_text(encoding="utf-8"))
            except Exception as exc:
                logger.warning("Could not read document metadata sidecar for %s: %s", document_id, exc)
        return None

    def update_document_metadata(self, document_id: str, updates: Dict[str, Any]) -> None:
        """Update fields in the persisted document metadata sidecar."""
        existing = self.get_document_metadata(document_id) or {"document_id": document_id}
        existing.update(updates)
        self.save_document_metadata(document_id, existing)

    def find_document_path(self, document_id: str) -> Optional[Path]:
        """Find the on-disk storage path of an uploaded document by its UUID."""
        clean_id = document_id.strip()
        matches = list(self.settings.upload_dir.glob(f"{clean_id}_*.pdf"))
        return matches[0] if matches else None

    async def index_document(
        self,
        document_id: str,
        embedding_service: "GeminiEmbeddingService",
        vectorstore_service: "VectorStoreService",
    ) -> DocumentIndexResponse:
        """Load saved PDF from disk, extract text, chunk, embed, and store into ChromaDB.

        Args:
            document_id: UUID of document to index.
            embedding_service: GeminiEmbeddingService instance.
            vectorstore_service: VectorStoreService instance.

        Returns:
            DocumentIndexResponse detailing model, dimensions, count, and processing time.

        Raises:
            DocumentNotFoundError: If document_id does not exist on disk.
        """
        start_time = time.perf_counter()
        doc_path = self.find_document_path(document_id)
        if not doc_path or not doc_path.exists():
            raise DocumentNotFoundError(document_id)

        # Extract safe filename from disk path: '{document_id}_{safe_filename}'
        raw_name = doc_path.name
        if raw_name.startswith(f"{document_id}_"):
            original_filename = raw_name[len(f"{document_id}_") :]
        else:
            original_filename = raw_name

        # Extract pages with PDFDocumentLoader
        total_pages, pages_data = PDFDocumentLoader.load_pdf(doc_path)

        # Chunk with DocumentTextSplitter
        chunks = self.splitter.split_pages_into_chunks(
            document_id=document_id,
            original_filename=original_filename,
            pages_data=pages_data,
        )

        if not chunks:
            elapsed = time.perf_counter() - start_time
            return DocumentIndexResponse(
                document_id=document_id,
                filename=original_filename,
                embedding_model=self.settings.gemini_embedding_model,
                embedding_dimensions=self.settings.embedding_dimension,
                indexed_chunks=0,
                indexing_status="no_chunks_to_index",
                processing_time_seconds=round(elapsed, 4),
            )

        # Generate embeddings via Gemini
        try:
            texts = [chunk.text for chunk in chunks]
            embeddings = embedding_service.embed_documents(texts)

            # Store in ChromaDB
            indexed_count = vectorstore_service.index_document_chunks(
                document_id=document_id,
                chunks=chunks,
                embeddings=embeddings,
            )

            # Update persisted metadata
            self.update_document_metadata(document_id, {
                "indexing_status": "indexed",
                "indexed_chunks": indexed_count,
                "total_chunks": len(chunks),
                "total_pages": total_pages,
                "embedding_model": self.settings.gemini_embedding_model,
                "indexed_at": datetime.now(timezone.utc).isoformat(),
            })
        except Exception as exc:
            self.update_document_metadata(document_id, {
                "indexing_status": "indexing_failed",
                "indexing_error": str(exc),
            })
            raise

        elapsed = time.perf_counter() - start_time
        return DocumentIndexResponse(
            document_id=document_id,
            filename=original_filename,
            embedding_model=self.settings.gemini_embedding_model,
            embedding_dimensions=self.settings.embedding_dimension,
            indexed_chunks=indexed_count,
            indexing_status="indexed",
            processing_time_seconds=round(elapsed, 4),
        )


def get_document_service() -> DocumentService:
    """Dependency injection provider for DocumentService."""
    return DocumentService()

