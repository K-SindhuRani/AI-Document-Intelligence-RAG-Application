"""Text Preprocessing and Cleaning Utilities.

Cleans and normalizes raw text extracted from PDF documents while
preserving semantic paragraphs, sentences, and document structure.
"""

import re
import unicodedata


def clean_extracted_text(text: str) -> str:
    """Clean and normalize raw extracted PDF text.

    Transformations:
    - Normalizes unicode characters (NFKC).
    - Unifies line breaks to standard Unix '\n'.
    - Recombines hyphenated words split across line breaks (e.g. 'docu-\\nment' -> 'document').
    - Normalizes inline horizontal whitespace (tabs, non-breaking spaces, multi-spaces) to single space.
    - Collapses excessive vertical whitespace (3+ consecutive newlines) to 2 newlines to preserve paragraphs.
    - Strips leading and trailing whitespace.

    Args:
        text: Raw text string from PDF page extraction.

    Returns:
        Cleaned, normalized text string.
    """
    if not text:
        return ""

    # 1. Normalize unicode (e.g. ligatures like 'fi' -> 'fi', full-width chars, non-breaking spaces)
    cleaned = unicodedata.normalize("NFKC", text)

    # 2. Standardize line endings to \n
    cleaned = cleaned.replace("\r\n", "\n").replace("\r", "\n")

    # 3. Rejoin hyphenated words split across lines (e.g. 'informa-\ntion' -> 'information')
    # Matches letter + hyphen + newline + letter
    cleaned = re.sub(r"(\b[a-zA-Z]+)-\n([a-zA-Z]+\b)", r"\1\2", cleaned)

    # 4. Normalize inline horizontal spaces (tabs, multiple spaces) except newlines
    # Replace horizontal whitespace with a single space
    cleaned = re.sub(r"[^\S\n]+", " ", cleaned)

    # 5. Remove trailing/leading spaces on each individual line
    cleaned = "\n".join(line.strip() for line in cleaned.split("\n"))

    # 6. Collapse excessive blank lines (more than 2 consecutive newlines to 2 newlines)
    cleaned = re.sub(r"\n{3,}", "\n\n", cleaned)

    # 7. Strip outer whitespace
    return cleaned.strip()

