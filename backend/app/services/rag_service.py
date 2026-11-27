"""RAG Pipeline Service.

Coordinates semantic retrieval, prompt construction with strict grounding,
Gemini response synthesis, and structured citation attribution.
"""

import logging
import re
import time
from typing import List, Optional
from fastapi import Depends

from backend.app.config import get_settings, Settings
from backend.app.rag.prompt_templates import (
    RAG_SYSTEM_INSTRUCTION,
    build_rag_prompt,
)
from backend.app.schemas.rag import CitationItem, RAGQueryResponse
from backend.app.schemas.search import SearchResultItem
from backend.app.services.embedding_service import (
    GeminiEmbeddingService,
    get_embedding_service,
)
from backend.app.services.gemini_service import (
    GeminiService,
    get_gemini_service,
)
from backend.app.services.vectorstore_service import (
    VectorStoreService,
    get_vectorstore_service,
)

logger = logging.getLogger(__name__)


class RAGServiceError(Exception):
    """Base exception for RAG pipeline operations."""

    def __init__(self, message: str, error_code: str = "RAG_ERROR", status_code: int = 500):
        super().__init__(message)
        self.message = message
        self.error_code = error_code
        self.status_code = status_code


class DocumentNotIndexedError(RAGServiceError):
    """Raised when querying a document that has not been indexed in ChromaDB."""

    def __init__(self, document_id: str):
        super().__init__(
            message=f"Document with ID '{document_id}' is not indexed in the vector store. Please index it first.",
            error_code="DOCUMENT_NOT_INDEXED",
            status_code=404,
        )


class RAGService:
    """Service orchestrating Retrieval-Augmented Generation workflows."""

    def __init__(
        self,
        gemini_service: Optional[GeminiService] = None,
        embedding_service: Optional[GeminiEmbeddingService] = None,
        vectorstore_service: Optional[VectorStoreService] = None,
        settings: Optional[Settings] = None,
    ):
        self.settings = settings or get_settings()
        self.gemini_service = gemini_service or get_gemini_service()
        self.embedding_service = embedding_service or get_embedding_service()
        self.vectorstore_service = vectorstore_service or get_vectorstore_service()

    async def answer_question(
        self,
        question: str,
        document_id: Optional[str] = None,
        top_k: int = 5,
        temperature: float = 0.2,
    ) -> RAGQueryResponse:
        """Execute the end-to-end RAG pipeline to answer a question.

        Args:
            question: User's natural language question.
            document_id: Optional UUID filter to scope search to a single document.
            top_k: Number of relevant context chunks to retrieve.
            temperature: Sampling temperature for Gemini synthesis.

        Returns:
            RAGQueryResponse containing answer, citations, and metadata.

        Raises:
            RAGServiceError: On validation, retrieval, or synthesis error.
            DocumentNotIndexedError: If document_id is not found in ChromaDB.
        """
        start_time = time.perf_counter()

        # 1. Validate question
        clean_question = question.strip() if question else ""
        if not clean_question:
            raise RAGServiceError(
                message="Question cannot be empty.",
                error_code="INVALID_QUESTION",
                status_code=400,
            )

        # 2. Check document index status if scoped to a specific document
        clean_doc_id = document_id.strip() if document_id else None
        if clean_doc_id:
            status = self.vectorstore_service.get_document_index_status(clean_doc_id)
            if not status.get("is_indexed", False):
                raise DocumentNotIndexedError(clean_doc_id)

        # 3. Check overall vector store availability
        if self.vectorstore_service.total_chunks_count() == 0:
            elapsed = time.perf_counter() - start_time
            return RAGQueryResponse(
                question=clean_question,
                answer="No documents have been indexed yet. Please upload and index a PDF document before asking questions.",
                document_id=clean_doc_id,
                model=self.settings.gemini_model,
                grounded=False,
                total_sources=0,
                citations=[],
                processing_time_seconds=round(elapsed, 4),
            )

        # 4. Generate query embedding (task_type=RETRIEVAL_QUERY)
        query_vector = self.embedding_service.embed_query(clean_question)

        # 5. Retrieve top-k nearest chunks from ChromaDB
        matched_chunks: List[SearchResultItem] = self.vectorstore_service.search_similar_chunks(
            query_embedding=query_vector,
            top_k=top_k,
            document_id=clean_doc_id,
        )

        # Apply semantic domain expansion for natural language expressions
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
        ]

        lower_q = clean_question.lower()
        expansion_query = None
        for pattern, expansion in semantic_patterns:
            if re.search(pattern, lower_q):
                expansion_query = expansion
                break

        if expansion_query:
            try:
                exp_vector = self.embedding_service.embed_query(expansion_query)
                extra_chunks = self.vectorstore_service.search_similar_chunks(
                    query_embedding=exp_vector,
                    top_k=top_k,
                    document_id=clean_doc_id,
                )
                chunk_map = {c.chunk_id: c for c in matched_chunks}
                for c in extra_chunks:
                    if c.chunk_id not in chunk_map or c.distance < chunk_map[c.chunk_id].distance:
                        chunk_map[c.chunk_id] = c
                matched_chunks = sorted(chunk_map.values(), key=lambda x: x.distance)[: top_k * 2]
            except Exception as exc:
                logger.warning("RAG semantic query expansion fallback: %s", exc)

        # 6. Handle case where no relevant chunks are retrieved
        if not matched_chunks:
            elapsed = time.perf_counter() - start_time
            return RAGQueryResponse(
                question=clean_question,
                answer="The provided document(s) do not contain sufficient information to answer this question.",
                document_id=clean_doc_id,
                model=self.settings.gemini_model,
                grounded=False,
                total_sources=0,
                citations=[],
                processing_time_seconds=round(elapsed, 4),
            )

        # 7. Build grounded prompt and call Gemini for synthesis
        prompt = build_rag_prompt(question=clean_question, chunks=matched_chunks)

        gen_result = self.gemini_service.generate_text(
            prompt=prompt,
            model_name=self.settings.gemini_model,
            system_instruction=RAG_SYSTEM_INSTRUCTION,
            temperature=temperature,
        )

        answer_text = gen_result.get("text", "").strip()
        if not answer_text:
            answer_text = "The provided document(s) do not contain sufficient information to answer this question."

        # 8. Build structured citations
        citations: List[CitationItem] = []
        for chunk in matched_chunks:
            snippet = chunk.text.strip()
            if len(snippet) > 250:
                snippet = snippet[:250] + "..."

            citations.append(
                CitationItem(
                    chunk_id=chunk.chunk_id,
                    document_id=chunk.document_id,
                    filename=chunk.filename,
                    page_number=chunk.page_number,
                    chunk_index=chunk.chunk_index,
                    snippet=snippet,
                    distance=chunk.distance,
                )
            )

        elapsed = time.perf_counter() - start_time
        return RAGQueryResponse(
            question=clean_question,
            answer=answer_text,
            document_id=clean_doc_id,
            model=gen_result.get("model", self.settings.gemini_model),
            grounded=True,
            total_sources=len(citations),
            citations=citations,
            processing_time_seconds=round(elapsed, 4),
        )


def get_rag_service(
    gemini_service: GeminiService = Depends(get_gemini_service),
    embedding_service: GeminiEmbeddingService = Depends(get_embedding_service),
    vectorstore_service: VectorStoreService = Depends(get_vectorstore_service),
) -> RAGService:
    """Dependency injection provider for RAGService."""
    return RAGService(
        gemini_service=gemini_service,
        embedding_service=embedding_service,
        vectorstore_service=vectorstore_service,
    )
