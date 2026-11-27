"""PDF Document Loader and Text Extractor.

Extracts page-by-page text and metadata from PDF files using PyPDF.
Gracefully handles corrupted, encrypted, empty, and image-only (scanned) PDFs.
"""

from io import BytesIO
import logging
from pathlib import Path
from typing import Dict, List, Tuple, Union
import pypdf
from pypdf.errors import PdfReadError

from backend.app.utils.text_cleaner import clean_extracted_text

logger = logging.getLogger(__name__)


class DocumentLoaderError(Exception):
    """Base exception for document loading failures."""

    def __init__(self, message: str, error_code: str = "LOADER_ERROR", status_code: int = 400):
        super().__init__(message)
        self.message = message
        self.error_code = error_code
        self.status_code = status_code


class CorruptedPDFError(DocumentLoaderError):
    """Raised when the PDF file structure is corrupted or unreadable."""

    def __init__(self, details: str = ""):
        super().__init__(
            message=f"The uploaded PDF file is corrupted or improperly formatted. {details}".strip(),
            error_code="CORRUPTED_PDF",
            status_code=400,
        )


class PasswordProtectedPDFError(DocumentLoaderError):
    """Raised when the PDF is encrypted and requires a password."""

    def __init__(self):
        super().__init__(
            message="The uploaded PDF is password-protected or encrypted. Please remove the password before uploading.",
            error_code="PASSWORD_PROTECTED_PDF",
            status_code=422,
        )


class EmptyPDFError(DocumentLoaderError):
    """Raised when the PDF has 0 pages or 0 bytes."""

    def __init__(self):
        super().__init__(
            message="The uploaded PDF contains no pages or is empty.",
            error_code="EMPTY_PDF",
            status_code=400,
        )


class PDFDocumentLoader:
    """Extracts raw text and metadata page-by-page from PDF files."""

    @staticmethod
    def validate_pdf_stream(stream_or_bytes: Union[bytes, BytesIO]) -> None:
        """Validate that the provided byte stream begins with the PDF magic header '%PDF-'."""
        if isinstance(stream_or_bytes, bytes):
            sample = stream_or_bytes[:1024]
        else:
            curr_pos = stream_or_bytes.tell()
            sample = stream_or_bytes.read(1024)
            stream_or_bytes.seek(curr_pos)

        if not sample:
            raise EmptyPDFError()

        # Check for %PDF- magic signature (standard across all PDF versions)
        if b"%PDF-" not in sample:
            raise CorruptedPDFError("Missing valid PDF header signature (%PDF-).")

    @classmethod
    def load_pdf(
        cls,
        source: Union[bytes, BytesIO, Path, str],
    ) -> Tuple[int, List[Dict[str, Union[int, str]]]]:
        """Load and extract text from every page of a PDF.

        Args:
            source: Raw PDF bytes, BytesIO stream, or Path to a local PDF file.

        Returns:
            Tuple of:
                - total_pages: Total number of pages in the PDF.
                - pages_data: List of dicts with 'page_number' (1-based), 'raw_text', and 'cleaned_text'.

        Raises:
            EmptyPDFError: If the document has no pages.
            CorruptedPDFError: If PyPDF cannot parse the PDF.
            PasswordProtectedPDFError: If the PDF is encrypted.
        """
        # If path provided, read bytes
        if isinstance(source, (str, Path)):
            path = Path(source)
            if not path.exists() or path.stat().st_size == 0:
                raise EmptyPDFError()
            stream = BytesIO(path.read_bytes())
        elif isinstance(source, bytes):
            if len(source) == 0:
                raise EmptyPDFError()
            stream = BytesIO(source)
        else:
            stream = source

        cls.validate_pdf_stream(stream)

        try:
            reader = pypdf.PdfReader(stream)
        except PdfReadError as exc:
            logger.error("PyPDF PdfReadError on initialization: %s", exc)
            raise CorruptedPDFError(str(exc))
        except Exception as exc:
            logger.error("Failed to parse PDF: %s", exc)
            raise CorruptedPDFError(str(exc))

        # Check encryption
        if reader.is_encrypted:
            try:
                # Attempt empty password decryption
                decrypted = reader.decrypt("")
                if decrypted == 0:
                    raise PasswordProtectedPDFError()
            except Exception:
                raise PasswordProtectedPDFError()

        total_pages = len(reader.pages)
        if total_pages == 0:
            raise EmptyPDFError()

        pages_data: List[Dict[str, Union[int, str]]] = []

        for idx, page in enumerate(reader.pages):
            page_num = idx + 1
            try:
                raw_text = page.extract_text() or ""
            except Exception as exc:
                logger.warning("Failed to extract text from page %d: %s", page_num, exc)
                raw_text = ""

            cleaned_text = clean_extracted_text(raw_text)
            pages_data.append({
                "page_number": page_num,
                "raw_text": raw_text,
                "cleaned_text": cleaned_text,
            })

        return total_pages, pages_data

