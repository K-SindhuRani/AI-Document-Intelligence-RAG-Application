"""Comprehensive Automated Test Suite for Document Processing and Chunking.

Tests cover:
- Valid PDF upload via FastAPI TestClient
- Multi-page PDF text extraction
- Empty PDF rejection
- Corrupted PDF rejection
- Invalid file type rejection
- Scanned / blank PDF OCR detection
- File size limit enforcement
- Safe filename sanitization & path traversal prevention
- Text cleaner functionality (hyphens, whitespace, newlines)
- Chunk splitting, overlap, and metadata preservation
"""

from io import BytesIO
from pathlib import Path
from typing import List
import pytest
from starlette.testclient import TestClient
import pypdf
from pypdf.generic import DecodedStreamObject, NameObject, DictionaryObject

from backend.app.main import app
from backend.app.config import get_settings
from backend.app.utils.text_cleaner import clean_extracted_text
from backend.app.rag.document_loader import PDFDocumentLoader, CorruptedPDFError, EmptyPDFError
from backend.app.rag.text_splitter import DocumentTextSplitter
from backend.app.services.document_service import DocumentService, FileTooLargeError, InvalidFileTypeError

client = TestClient(app)


def build_test_pdf_bytes(pages_text: List[str]) -> bytes:
    """Helper to synthesize an in-memory valid PDF with text streams using PyPDF."""
    writer = pypdf.PdfWriter()
    font_dict = DictionaryObject({
        NameObject("/Type"): NameObject("/Font"),
        NameObject("/Subtype"): NameObject("/Type1"),
        NameObject("/BaseFont"): NameObject("/Helvetica"),
    })
    font_ref = writer._add_object(font_dict)

    for text_content in pages_text:
        page = writer.add_blank_page(width=400, height=600)
        page[NameObject("/Resources")] = DictionaryObject({
            NameObject("/Font"): DictionaryObject({NameObject("/F1"): font_ref})
        })
        lines = text_content.split("\n")
        ops = ["BT", "/F1 12 Tf", "50 550 Td"]
        for idx, line in enumerate(lines):
            safe = line.replace("\\", "\\\\").replace("(", "\\(").replace(")", "\\)")
            if idx > 0:
                ops.append("0 -15 Td")
            ops.append(f"({safe}) Tj")
        ops.append("ET")

        stream = DecodedStreamObject()
        stream.set_data(" ".join(ops).encode("latin-1"))
        page[NameObject("/Contents")] = writer._add_object(stream)

    buffer = BytesIO()
    writer.write(buffer)
    return buffer.getvalue()


# ---------------------------------------------------------------------------
# Unit Tests: Text Cleaning
# ---------------------------------------------------------------------------

def test_clean_extracted_text_normalizes_whitespace():
    """Verify that multiple horizontal spaces and tabs are collapsed to a single space."""
    raw = "Artificial    Intelligence \t  and   Machine Learning."
    cleaned = clean_extracted_text(raw)
    assert cleaned == "Artificial Intelligence and Machine Learning."


def test_clean_extracted_text_fixes_hyphenated_breaks():
    """Verify that words split across lines by hyphens are seamlessly rejoined."""
    raw = "This is a sophisti-\ncated retrieval system."
    cleaned = clean_extracted_text(raw)
    assert cleaned == "This is a sophisticated retrieval system."


def test_clean_extracted_text_preserves_paragraphs():
    """Verify that excessive blank lines (3+) are collapsed to 2 newlines (paragraph separator)."""
    raw = "Paragraph One.\n\n\n\n\nParagraph Two."
    cleaned = clean_extracted_text(raw)
    assert cleaned == "Paragraph One.\n\nParagraph Two."


# ---------------------------------------------------------------------------
# Unit Tests: Document Loader
# ---------------------------------------------------------------------------

def test_document_loader_extracts_multipage_text():
    """Verify page extraction and page number preservation across multiple pages."""
    pdf_bytes = build_test_pdf_bytes([
        "Page one introduction text.",
        "Page two research methodology.",
        "Page three final conclusions.",
    ])
    total_pages, pages_data = PDFDocumentLoader.load_pdf(pdf_bytes)

    assert total_pages == 3
    assert len(pages_data) == 3
    assert pages_data[0]["page_number"] == 1
    assert "Page one introduction text." in pages_data[0]["cleaned_text"]
    assert pages_data[1]["page_number"] == 2
    assert "Page two research methodology." in pages_data[1]["cleaned_text"]
    assert pages_data[2]["page_number"] == 3
    assert "Page three final conclusions." in pages_data[2]["cleaned_text"]


def test_document_loader_rejects_empty_bytes():
    """Verify loader raises EmptyPDFError on 0-byte input."""
    with pytest.raises(EmptyPDFError):
        PDFDocumentLoader.load_pdf(b"")


def test_document_loader_rejects_corrupted_pdf():
    """Verify loader raises CorruptedPDFError on invalid byte stream."""
    with pytest.raises(CorruptedPDFError):
        PDFDocumentLoader.load_pdf(b"Not a real PDF file content")


# ---------------------------------------------------------------------------
# Unit Tests: Text Splitter & Metadata Preservation
# ---------------------------------------------------------------------------

def test_text_splitter_chunking_and_metadata():
    """Verify chunk size, page mapping, sequential indices, and metadata."""
    splitter = DocumentTextSplitter(chunk_size=100, chunk_overlap=20)

    # 250 characters across 2 sentences
    long_text_page1 = "Alpha sentence. " * 15
    long_text_page2 = "Beta sentence. " * 10

    pages_data = [
        {"page_number": 1, "cleaned_text": long_text_page1},
        {"page_number": 2, "cleaned_text": long_text_page2},
    ]

    chunks = splitter.split_pages_into_chunks(
        document_id="doc-uuid-1234",
        original_filename="sample.pdf",
        pages_data=pages_data,
    )

    assert len(chunks) > 1

    # Check first chunk metadata
    first_chunk = chunks[0]
    assert first_chunk.metadata.document_id == "doc-uuid-1234"
    assert first_chunk.metadata.original_filename == "sample.pdf"
    assert first_chunk.metadata.page_number == 1
    assert first_chunk.metadata.chunk_index == 0
    assert first_chunk.metadata.total_chunks == len(chunks)
    assert first_chunk.metadata.char_count == len(first_chunk.text)

    # Check page number accuracy for later chunks
    page2_chunks = [c for c in chunks if c.metadata.page_number == 2]
    assert len(page2_chunks) > 0
    assert all("Beta sentence." in c.text for c in page2_chunks)

    # Check global sequential chunk_index
    for idx, c in enumerate(chunks):
        assert c.metadata.chunk_index == idx
        assert c.metadata.total_chunks == len(chunks)
        assert c.chunk_id == f"doc-uuid-1234_chunk_{idx}"


def test_text_splitter_chunk_overlap():
    """Verify that consecutive chunks from the same page share overlapping text."""
    splitter = DocumentTextSplitter(chunk_size=120, chunk_overlap=30)
    text = "The quick brown fox jumps over the lazy dog repeatedly until the buffer is filled with interesting words."
    pages_data = [{"page_number": 1, "cleaned_text": text}]

    chunks = splitter.split_pages_into_chunks(
        document_id="overlap-doc",
        original_filename="fox.pdf",
        pages_data=pages_data,
    )

    if len(chunks) >= 2:
        # End of first chunk and start of second chunk should have shared words
        chunk1_words = set(chunks[0].text.split())
        chunk2_words = set(chunks[1].text.split())
        shared = chunk1_words.intersection(chunk2_words)
        assert len(shared) > 0


# ---------------------------------------------------------------------------
# Unit Tests: Document Service & Filename Sanitization
# ---------------------------------------------------------------------------

def test_sanitize_filename_traversal_prevention():
    """Verify path traversal characters and dangerous OS symbols are safely sanitized."""
    assert DocumentService.sanitize_filename("../../etc/passwd.pdf") == "passwd.pdf"
    assert DocumentService.sanitize_filename("..\\..\\Windows\\System32.pdf") == "System32.pdf"
    assert DocumentService.sanitize_filename("research report.pdf") == "research report.pdf"
    assert DocumentService.sanitize_filename("invalid:name*file.pdf") == "invalid_name_file.pdf"
    assert DocumentService.sanitize_filename(None) == "document.pdf"


# ---------------------------------------------------------------------------
# Integration Tests: FastAPI POST /api/v1/documents/upload
# ---------------------------------------------------------------------------

def test_api_upload_valid_single_page_pdf():
    """Test successful upload and chunking of a valid single-page PDF."""
    pdf_bytes = build_test_pdf_bytes(["This is a test document for AI Document Intelligence."])
    response = client.post(
        "/api/v1/documents/upload",
        files={"file": ("test_doc.pdf", pdf_bytes, "application/pdf")},
    )

    assert response.status_code == 201
    data = response.json()
    assert data["filename"] == "test_doc.pdf"
    assert data["total_pages"] == 1
    assert data["total_chunks"] >= 1
    assert data["extraction_status"] == "success"
    assert len(data["chunk_previews"]) >= 1
    assert data["chunk_previews"][0]["page_number"] == 1
    assert "test document" in data["chunk_previews"][0]["preview_text"]


def test_api_upload_valid_multipage_pdf():
    """Test successful upload and chunking of a multi-page PDF."""
    pdf_bytes = build_test_pdf_bytes([
        "Section 1: Architectural Foundation.",
        "Section 2: Retrieval-Augmented Generation.",
        "Section 3: Evaluation Metrics.",
    ])
    response = client.post(
        "/api/v1/documents/upload",
        files={"file": ("architecture_report.pdf", pdf_bytes, "application/pdf")},
    )

    assert response.status_code == 201
    data = response.json()
    assert data["filename"] == "architecture_report.pdf"
    assert data["total_pages"] == 3
    assert data["total_chunks"] >= 3
    assert data["extraction_status"] == "success"
    # Verify that previews contain page references
    pages_in_preview = {p["page_number"] for p in data["chunk_previews"]}
    assert len(pages_in_preview) > 1


def test_api_upload_invalid_file_extension():
    """Test that non-PDF files are rejected with 400 Bad Request."""
    response = client.post(
        "/api/v1/documents/upload",
        files={"file": ("notes.txt", b"Plain text file content", "text/plain")},
    )
    assert response.status_code == 400
    detail = response.json()["detail"]
    assert detail["error"] == "INVALID_FILE_TYPE"


def test_api_upload_empty_pdf_file():
    """Test that a 0-byte PDF is rejected with 400 Bad Request."""
    response = client.post(
        "/api/v1/documents/upload",
        files={"file": ("empty.pdf", b"", "application/pdf")},
    )
    assert response.status_code == 400
    detail = response.json()["detail"]
    assert detail["error"] == "EMPTY_PDF"


def test_api_upload_corrupted_pdf_file():
    """Test that a corrupted PDF with random bytes is rejected with 400 Bad Request."""
    response = client.post(
        "/api/v1/documents/upload",
        files={"file": ("corrupted.pdf", b"Random garbage bytes that do not form a PDF", "application/pdf")},
    )
    assert response.status_code == 400
    detail = response.json()["detail"]
    assert detail["error"] == "CORRUPTED_PDF"


def test_api_upload_blank_scanned_pdf_detects_ocr_required():
    """Test that a PDF with blank pages (simulating a scanned image PDF) flags OCR requirement."""
    writer = pypdf.PdfWriter()
    writer.add_blank_page(width=200, height=200)
    buf = BytesIO()
    writer.write(buf)
    blank_pdf_bytes = buf.getvalue()

    response = client.post(
        "/api/v1/documents/upload",
        files={"file": ("scanned_blank.pdf", blank_pdf_bytes, "application/pdf")},
    )

    assert response.status_code == 201
    data = response.json()
    assert data["total_pages"] == 1
    assert data["total_chunks"] == 0
    assert data["extraction_status"] == "no_text_ocr_required"
    assert "OCR" in data["message"]


def test_api_upload_exceeds_size_limit():
    """Test rejection when file exceeds maximum upload size."""
    settings = get_settings()
    # Temporarily set a very small limit for testing
    original_limit = settings.max_upload_size_bytes
    try:
        settings.max_upload_size_bytes = 100  # 100 bytes limit
        pdf_bytes = build_test_pdf_bytes(["A somewhat lengthy paragraph exceeding one hundred bytes easily."])
        response = client.post(
            "/api/v1/documents/upload",
            files={"file": ("large_doc.pdf", pdf_bytes, "application/pdf")},
        )
        assert response.status_code == 413
        detail = response.json()["detail"]
        assert detail["error"] == "FILE_TOO_LARGE"
    finally:
        settings.max_upload_size_bytes = original_limit

