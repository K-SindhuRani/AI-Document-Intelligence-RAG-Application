"""Conversational Research Agent API Routes.

Provides endpoints for multi-turn LangGraph agent workflows,
conversation history retrieval, and session management with SQLite persistence.
"""

import logging
import time
from typing import Any, Dict, List, Optional
import uuid

from fastapi import APIRouter, Depends, HTTPException, Path as FastApiPath, status

from backend.app.agent.checkpoint import SqliteSaver
from backend.app.agent.graph import create_research_graph
from backend.app.agent.memory import ConversationStore, get_conversation_store
from backend.app.agent.nodes import AgentNodes, get_agent_nodes
from backend.app.agent.state import AgentState
from backend.app.agent.tools import DocumentAgentTools, get_agent_tools
from backend.app.config import get_settings, Settings
from backend.app.schemas.chat import (
    ChatDeleteResponse,
    ChatHistoryResponse,
    ChatMessageItem,
    ChatRequest,
    ChatResponse,
    RetrievedChunksSummary,
)
from backend.app.schemas.rag import CitationItem
from backend.app.services.gemini_service import GeminiNotConfiguredError, GeminiService, get_gemini_service

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/chat", tags=["Agentic Chat / LangGraph"])


def get_sqlite_saver(settings: Settings = Depends(get_settings)) -> SqliteSaver:
    """Dependency injection provider for SQLite LangGraph checkpointer."""
    return SqliteSaver(settings.checkpoint_db_path)


@router.post(
    "",
    response_model=ChatResponse,
    status_code=status.HTTP_200_OK,
    summary="Send a message to the LangGraph conversational research agent",
    description=(
        "Executes a stateful LangGraph agentic workflow: analyzes query context, decomposes "
        "complex questions, retrieves from ChromaDB, evaluates relevance, retries if necessary, "
        "synthesizes a strictly grounded response via Gemini 2.5 Flash, and validates citations."
    ),
    responses={
        200: {"description": "Grounded answer synthesized with source citations and conversation state"},
        400: {"description": "Bad Request - Empty message or invalid payload"},
        404: {"description": "Not Found - Specified document ID is not indexed"},
        429: {"description": "Too Many Requests - Gemini quota exceeded"},
        503: {"description": "Service Unavailable - Gemini API key not configured"},
        500: {"description": "Internal Server Error - Graph execution or storage failure"},
    },
)
async def chat_with_agent(
    request: ChatRequest,
    conv_store: ConversationStore = Depends(get_conversation_store),
    saver: SqliteSaver = Depends(get_sqlite_saver),
    nodes: AgentNodes = Depends(get_agent_nodes),
    settings: Settings = Depends(get_settings),
) -> ChatResponse:
    """Execute LangGraph conversational research cycle for user message."""
    start_time = time.perf_counter()
    clean_message = request.message.strip()

    if not clean_message:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail={"error": "INVALID_MESSAGE", "message": "Message cannot be empty."},
        )

    # 1. Manage Conversation Session
    conversation_id = request.conversation_id.strip() if request.conversation_id else str(uuid.uuid4())
    session = conv_store.get_or_create_conversation(
        conversation_id=conversation_id,
        document_id=request.document_id.strip() if request.document_id else None,
    )

    # 2. Check Document Scope Validation (if document_id filter is specified)
    effective_doc_id = session.document_id
    if effective_doc_id:
        doc_info = nodes.tools.get_document_information(effective_doc_id)
        if not doc_info.get("is_indexed", False):
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail={
                    "error": "DOCUMENT_NOT_INDEXED",
                    "message": f"Document '{effective_doc_id}' is not indexed in the vector store.",
                },
            )

    # 3. Retrieve prior dialogue turns for context management
    history_records = conv_store.get_history(
        conversation_id=conversation_id,
        limit=settings.max_conversation_history_turns,
    )
    history_dicts = [{"role": r.role, "content": r.content} for r in history_records]

    # Record user message in application conversation store
    conv_store.add_message(conversation_id=conversation_id, role="user", content=clean_message)

    # 4. Compile graph with checkpointer and execute
    graph = create_research_graph(nodes=nodes, checkpointer=saver, settings=settings)

    initial_state: AgentState = {
        "conversation_id": conversation_id,
        "document_id": effective_doc_id,
        "user_message": clean_message,
        "conversation_history": history_dicts,
        "retry_count": 0,
        "retrieved_chunks": [],
        "search_queries": [clean_message],
    }

    config = {"configurable": {"thread_id": conversation_id}}

    try:
        final_state = graph.invoke(initial_state, config=config)
    except GeminiNotConfiguredError as exc:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail={"error": exc.error_code, "message": exc.message},
        )
    except Exception as exc:
        logger.error("LangGraph execution failure: %s", exc, exc_info=True)
        err_msg = str(exc)
        if "quota" in err_msg.lower() or "429" in err_msg:
            raise HTTPException(
                status_code=status.HTTP_429_TOO_MANY_REQUESTS,
                detail={"error": "QUOTA_EXCEEDED", "message": "Gemini API rate limit or quota exceeded."},
            )
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail={"error": "AGENT_EXECUTION_ERROR", "message": f"Agent workflow execution error: {err_msg}"},
        )

    # 5. Extract results
    answer = final_state.get("generated_answer", "")
    citations_data = final_state.get("citations", [])
    chunks_data = final_state.get("retrieved_chunks", [])
    workflow_status = final_state.get("workflow_status", "success")
    intent = final_state.get("intent")
    search_queries = final_state.get("search_queries", [clean_message])

    # Convert citations to CitationItem models
    citations = [
        CitationItem(
            chunk_id=c.get("chunk_id", ""),
            document_id=c.get("document_id", ""),
            filename=c.get("filename", "unknown.pdf"),
            page_number=int(c.get("page_number", 1)),
            chunk_index=int(c.get("chunk_index", 0)),
            snippet=c.get("snippet", ""),
            distance=float(c.get("distance", 0.0)),
        )
        for c in citations_data
    ]

    # Save assistant turn to conversation store
    conv_store.add_message(
        conversation_id=conversation_id,
        role="assistant",
        content=answer,
        citations=[c.model_dump() for c in citations],
    )

    # Build summary of retrieved evidence
    distinct_docs = len({c.get("document_id") for c in chunks_data if c.get("document_id")})
    pages = sorted(list({int(c.get("page_number", 1)) for c in chunks_data if "page_number" in c}))
    summary = RetrievedChunksSummary(
        total_retrieved=len(chunks_data),
        distinct_documents=distinct_docs,
        pages_covered=pages,
    )

    elapsed = time.perf_counter() - start_time
    return ChatResponse(
        conversation_id=conversation_id,
        answer=answer,
        document_id=effective_doc_id,
        source_citations=citations,
        retrieved_chunks_summary=summary,
        workflow_status=workflow_status,
        intent=intent,
        search_queries=search_queries,
        processing_time_seconds=round(elapsed, 4),
    )


@router.get(
    "/{conversation_id}/history",
    response_model=ChatHistoryResponse,
    summary="Retrieve complete conversation message history",
    description="Returns chronological message history with citations for the specified conversation ID.",
)
async def get_chat_history(
    conversation_id: str = FastApiPath(..., description="UUID of the conversation session"),
    conv_store: ConversationStore = Depends(get_conversation_store),
) -> ChatHistoryResponse:
    """Retrieve full message history for a conversation session."""
    clean_id = conversation_id.strip()
    session = conv_store.get_or_create_conversation(clean_id)
    history = conv_store.get_history(clean_id)

    if session.message_count == 0 and not history:
        # Check if conversation actually existed or is empty new
        pass

    message_items: List[ChatMessageItem] = []
    for r in history:
        cits = [
            CitationItem(
                chunk_id=c.get("chunk_id", ""),
                document_id=c.get("document_id", ""),
                filename=c.get("filename", "unknown.pdf"),
                page_number=int(c.get("page_number", 1)),
                chunk_index=int(c.get("chunk_index", 0)),
                snippet=c.get("snippet", ""),
                distance=float(c.get("distance", 0.0)),
            )
            for c in r.citations
        ]
        message_items.append(
            ChatMessageItem(
                id=r.id,
                role=r.role,
                content=r.content,
                citations=cits,
                created_at=r.created_at,
            )
        )

    return ChatHistoryResponse(
        conversation_id=clean_id,
        document_id=session.document_id,
        total_messages=len(message_items),
        messages=message_items,
    )


@router.delete(
    "/{conversation_id}",
    response_model=ChatDeleteResponse,
    summary="Delete conversation session, history, and checkpoint memory",
    description="Removes conversation metadata, all message turns, and associated LangGraph checkpoints from disk.",
)
async def delete_chat_session(
    conversation_id: str = FastApiPath(..., description="UUID of the conversation session to delete"),
    conv_store: ConversationStore = Depends(get_conversation_store),
    saver: SqliteSaver = Depends(get_sqlite_saver),
) -> ChatDeleteResponse:
    """Wipe a conversation session and its graph checkpoint state."""
    clean_id = conversation_id.strip()
    deleted = conv_store.delete_conversation(clean_id)
    saver.delete_thread(clean_id)

    if not deleted:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail={"error": "CONVERSATION_NOT_FOUND", "message": f"Conversation '{clean_id}' does not exist."},
        )

    return ChatDeleteResponse(
        conversation_id=clean_id,
        deleted=True,
        message=f"Conversation '{clean_id}' and all associated checkpoints were successfully deleted.",
    )
