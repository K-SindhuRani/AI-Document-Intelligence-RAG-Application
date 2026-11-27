"""Document Text Chunking Module.

Splits document text into semantically coherent chunks using LangChain's
RecursiveCharacterTextSplitter while maintaining accurate page numbers
and traceability metadata.
"""

from typing import Dict, List, Optional, Union
from langchain_text_splitters import RecursiveCharacterTextSplitter

from backend.app.config import get_settings
from backend.app.schemas.document import ChunkMetadata, DocumentChunk


class DocumentTextSplitter:
    """Chunks cleaned document pages into overlapping semantic segments with metadata."""

    def __init__(
        self,
        chunk_size: Optional[int] = None,
        chunk_overlap: Optional[int] = None,
    ):
        settings = get_settings()
        self.chunk_size = chunk_size if chunk_size is not None else settings.chunk_size
        self.chunk_overlap = chunk_overlap if chunk_overlap is not None else settings.chunk_overlap

        # Ensure valid configuration
        if self.chunk_size <= 0:
            raise ValueError("chunk_size must be greater than 0")
        if self.chunk_overlap < 0:
            raise ValueError("chunk_overlap must be non-negative")
        if self.chunk_overlap >= self.chunk_size:
            raise ValueError("chunk_overlap must be strictly less than chunk_size")

        # Configure LangChain RecursiveCharacterTextSplitter
        # Standard separator hierarchy prioritizes paragraphs (\n\n), then lines (\n), sentences (. ), then spaces
        self._splitter = RecursiveCharacterTextSplitter(
            chunk_size=self.chunk_size,
            chunk_overlap=self.chunk_overlap,
            length_function=len,
            separators=["\n\n", "\n", ". ", " ", ""],
            is_separator_regex=False,
        )

    def split_pages_into_chunks(
        self,
        document_id: str,
        original_filename: str,
        pages_data: List[Dict[str, Union[int, str]]],
    ) -> List[DocumentChunk]:
        """Split a list of per-page text dictionaries into global DocumentChunk objects.

        Splits page-by-page so every chunk maps to its exact originating page number.
        Post-calculates global chunk indices and total_chunks count.

        Args:
            document_id: Unique UUID of the document.
            original_filename: Original name of the uploaded PDF file.
            pages_data: List of dicts with 'page_number' and 'cleaned_text'.

        Returns:
            List of DocumentChunk instances with populated ChunkMetadata.
        """
        raw_chunks: List[dict] = []

        for page_item in pages_data:
            page_num = int(page_item["page_number"])
            cleaned_text = str(page_item.get("cleaned_text", "")).strip()

            if not cleaned_text:
                # Skip empty pages without creating zero-length chunks
                continue

            page_splits = self._splitter.split_text(cleaned_text)

            for split_text in page_splits:
                trimmed = split_text.strip()
                if trimmed:
                    raw_chunks.append({
                        "page_number": page_num,
                        "text": trimmed,
                        "char_count": len(trimmed),
                    })

        total_chunks = len(raw_chunks)
        final_chunks: List[DocumentChunk] = []

        for idx, item in enumerate(raw_chunks):
            chunk_id = f"{document_id}_chunk_{idx}"
            metadata = ChunkMetadata(
                document_id=document_id,
                original_filename=original_filename,
                page_number=item["page_number"],
                chunk_index=idx,
                total_chunks=total_chunks,
                char_count=item["char_count"],
            )
            final_chunks.append(
                DocumentChunk(
                    chunk_id=chunk_id,
                    text=item["text"],
                    metadata=metadata,
                )
            )

        return final_chunks

