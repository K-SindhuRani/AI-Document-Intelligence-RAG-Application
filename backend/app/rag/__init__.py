"""RAG (Retrieval-Augmented Generation) Package.

Modules:
- document_loader: PDF text and metadata extraction with PyPDF
- text_splitter: Semantic recursive text chunking with metadata preservation
- prompt_templates: Strict context grounding instructions and prompt assembly
"""

from backend.app.rag.document_loader import (
    PDFDocumentLoader,
    DocumentLoaderError,
    CorruptedPDFError,
    PasswordProtectedPDFError,
    EmptyPDFError,
)
from backend.app.rag.text_splitter import DocumentTextSplitter
from backend.app.rag.prompt_templates import (
    RAG_SYSTEM_INSTRUCTION,
    format_context_sources,
    build_rag_prompt,
)

__all__ = [
    "PDFDocumentLoader",
    "DocumentLoaderError",
    "CorruptedPDFError",
    "PasswordProtectedPDFError",
    "EmptyPDFError",
    "DocumentTextSplitter",
    "RAG_SYSTEM_INSTRUCTION",
    "format_context_sources",
    "build_rag_prompt",
]
