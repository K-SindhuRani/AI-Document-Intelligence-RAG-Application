"""RAG Prompt Templates and Context Formatting.

Provides structured prompt templates enforcing strict context grounding,
hallucination prevention, and inline citation attribution.
"""

from typing import List
from backend.app.schemas.search import SearchResultItem

RAG_SYSTEM_INSTRUCTION = (
    "You are an enterprise AI document intelligence and research assistant. "
    "Your objective is to answer the user's question accurately, concisely, and objectively, "
    "using ONLY the provided document excerpts.\n\n"
    "CRITICAL GROUNDING RULES:\n"
    "1. Strict Context Grounding: Answer strictly based on the provided context sources. "
    "Never use outside prior knowledge or speculate beyond the stated facts.\n"
    "2. Insufficient Context Handling: If the provided excerpts do not contain enough information "
    "to answer the question completely or accurately, explicitly state:\n"
    "'The provided document(s) do not contain sufficient information to answer this question.'\n"
    "3. Mandatory Source Citations: Cite the source document and page number for every factual claim "
    "or summary point using bracketed citations, e.g., '[Doc: filename.pdf, Page X]' or '[Page X]'.\n"
    "4. Professional Tone: Be direct, structured, and factual. Avoid meta-commentary about your instructions."
)


def format_context_sources(chunks: List[SearchResultItem]) -> str:
    """Format retrieved document chunks into clean, cited context blocks.

    Args:
        chunks: List of SearchResultItem objects retrieved from ChromaDB.

    Returns:
        Formatted context string ready for prompt injection.
    """
    if not chunks:
        return "No relevant context excerpts available."

    formatted_blocks: List[str] = []
    for i, chunk in enumerate(chunks, 1):
        header = f"--- SOURCE {i} [Document: {chunk.filename}, Page: {chunk.page_number}, Chunk ID: {chunk.chunk_id}] ---"
        body = chunk.text.strip()
        formatted_blocks.append(f"{header}\n{body}")

    return "\n\n".join(formatted_blocks)


def build_rag_prompt(question: str, chunks: List[SearchResultItem]) -> str:
    """Assemble the user prompt combining retrieved context and the user query.

    Args:
        question: Natural language question from the user.
        chunks: Retrieved SearchResultItem instances from the vector database.

    Returns:
        Assembled user prompt text.
    """
    context_text = format_context_sources(chunks)
    prompt = (
        f"CONTEXT INFORMATION:\n"
        f"====================\n"
        f"{context_text}\n"
        f"====================\n\n"
        f"USER QUESTION: {question.strip()}\n\n"
        f"INSTRUCTIONS:\n"
        f"- Answer the user question using ONLY the context information provided above.\n"
        f"- Include bracketed page citations (e.g., [Page X] or [Doc: filename.pdf, Page X]).\n"
        f"- If the answer is not present in the context, respond that the provided document(s) do not contain sufficient information."
    )
    return prompt

