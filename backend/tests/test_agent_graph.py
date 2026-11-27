"""Unit Tests for LangGraph Research Agent Workflow Nodes and Routing."""

from unittest.mock import MagicMock
import pytest

from backend.app.agent.graph import create_research_graph, route_after_relevance
from backend.app.agent.nodes import AgentNodes
from backend.app.agent.state import AgentState
from backend.app.agent.tools import DocumentAgentTools
from backend.app.config import Settings
from backend.app.schemas.search import SearchResultItem
from backend.app.services.gemini_service import GeminiService
from backend.app.services.vectorstore_service import VectorStoreService


@pytest.fixture
def mock_settings():
    return Settings(
        relevance_distance_threshold=0.75,
        max_conversation_history_turns=4,
        max_agent_retries=1,
    )


def test_query_analyzer_simple_question(mock_settings):
    """Verify first-turn questions are tagged as new_question without LLM call."""
    mock_gemini = MagicMock(spec=GeminiService)
    mock_gemini.is_configured = True
    nodes = AgentNodes(gemini_service=mock_gemini, settings=mock_settings)

    state: AgentState = {
        "user_message": "What is the capital of France?",
        "conversation_history": [],
    }
    result = nodes.query_analyzer_node(state)
    assert result["intent"] == "new_question"
    assert result["search_queries"] == ["What is the capital of France?"]
    mock_gemini.generate_text.assert_not_called()


def test_query_analyzer_follow_up_with_history(mock_settings):
    """Verify follow-up questions containing pronouns are contextualized via Gemini."""
    mock_gemini = MagicMock(spec=GeminiService)
    mock_gemini.is_configured = True
    mock_gemini.generate_text.return_value = {
        "success": True,
        "text": "What is the population of France?",
    }
    nodes = AgentNodes(gemini_service=mock_gemini, settings=mock_settings)

    state: AgentState = {
        "user_message": "What is its population?",
        "conversation_history": [
            {"role": "user", "content": "Tell me about France."},
            {"role": "assistant", "content": "France is a country in Western Europe."},
        ],
    }
    result = nodes.query_analyzer_node(state)
    assert result["intent"] == "follow_up"
    assert result["search_queries"] == ["What is the population of France?"]
    mock_gemini.generate_text.assert_called_once()


def test_query_decomposer_simple_kept_intact(mock_settings):
    """Verify simple queries are not unnecessarily decomposed."""
    mock_gemini = MagicMock(spec=GeminiService)
    mock_gemini.is_configured = True
    nodes = AgentNodes(gemini_service=mock_gemini, settings=mock_settings)

    state: AgentState = {
        "user_message": "What is machine learning?",
        "search_queries": ["What is machine learning?"],
    }
    res = nodes.query_decomposer_node(state)
    assert res["search_queries"] == ["What is machine learning?"]
    mock_gemini.generate_text.assert_not_called()


def test_query_decomposer_complex_splits_queries(mock_settings):
    """Verify multi-part comparative question splits into sub-queries."""
    mock_gemini = MagicMock(spec=GeminiService)
    mock_gemini.is_configured = True
    mock_gemini.generate_text.return_value = {
        "success": True,
        "text": '["What is quarterly revenue in 2022?", "What are the expense trends in 2023?"]',
    }
    nodes = AgentNodes(gemini_service=mock_gemini, settings=mock_settings)

    state: AgentState = {
        "user_message": "Compare quarterly revenue in 2022 versus expense trends in 2023",
        "search_queries": ["Compare quarterly revenue in 2022 versus expense trends in 2023"],
    }
    res = nodes.query_decomposer_node(state)
    assert len(res["search_queries"]) == 2
    assert "revenue in 2022" in res["search_queries"][0]
    assert "expense trends in 2023" in res["search_queries"][1]


def test_relevance_evaluator_empty_database(mock_settings):
    """Verify empty database sets relevance_status to no_documents."""
    mock_tools = MagicMock(spec=DocumentAgentTools)
    mock_tools.total_chunks_count.return_value = 0

    nodes = AgentNodes(tools=mock_tools, settings=mock_settings)
    state: AgentState = {"retrieved_chunks": []}
    res = nodes.relevance_evaluator_node(state)
    assert res["relevance_status"] == "no_documents"


def test_relevance_evaluator_relevant_and_irrelevant_chunks(mock_settings):
    """Verify distance thresholds evaluate chunk sufficiency accurately."""
    mock_tools = MagicMock(spec=DocumentAgentTools)
    mock_tools.total_chunks_count.return_value = 10
    nodes = AgentNodes(tools=mock_tools, settings=mock_settings)

    # 1. Relevant retrieval (distance 0.35 <= threshold 0.75)
    state_rel: AgentState = {
        "retrieved_chunks": [{"chunk_id": "c1", "distance": 0.35}],
    }
    assert nodes.relevance_evaluator_node(state_rel)["relevance_status"] == "sufficient"

    # 2. Irrelevant retrieval (distance 0.95 > threshold 0.75)
    state_irrel: AgentState = {
        "retrieved_chunks": [{"chunk_id": "c2", "distance": 0.95}],
    }
    assert nodes.relevance_evaluator_node(state_irrel)["relevance_status"] == "insufficient"

    # 3. Empty chunks returned
    state_empty: AgentState = {"retrieved_chunks": []}
    assert nodes.relevance_evaluator_node(state_empty)["relevance_status"] == "insufficient"


def test_controlled_retry_routing_bounds():
    """Verify retry router bounds retries to max 1 iteration and never loops endlessly."""
    # First time insufficient: retry
    s1: AgentState = {"relevance_status": "insufficient", "retry_count": 0}
    assert route_after_relevance(s1) == "retry"

    # Second time insufficient (retry_count 1): terminate to generate
    s2: AgentState = {"relevance_status": "insufficient", "retry_count": 1}
    assert route_after_relevance(s2) == "generate"

    # Sufficient: generate immediately
    s3: AgentState = {"relevance_status": "sufficient", "retry_count": 0}
    assert route_after_relevance(s3) == "generate"

    # Empty collection: generate immediately
    s4: AgentState = {"relevance_status": "no_documents", "retry_count": 0}
    assert route_after_relevance(s4) == "generate"


def test_citation_validator_valid_and_hallucinated(mock_settings):
    """Verify valid chunk citations are linked and unretrieved pages are not cited."""
    nodes = AgentNodes(settings=mock_settings)

    retrieved = [
        {
            "chunk_id": "chunk-101",
            "document_id": "doc-1",
            "filename": "annual_report.pdf",
            "page_number": 3,
            "chunk_index": 0,
            "text": "Net income grew by 15% across European markets.",
            "distance": 0.2,
        }
    ]

    # Model references Page 3 (valid) and Page 99 (hallucinated / not in retrieved chunks)
    state: AgentState = {
        "workflow_status": "success",
        "generated_answer": "Net income grew by 15% [Doc: annual_report.pdf, Page 3]. Also taxes were lowered [Page 99].",
        "retrieved_chunks": retrieved,
    }

    result = nodes.citation_validator_node(state)
    citations = result["citations"]
    assert len(citations) == 1
    assert citations[0]["chunk_id"] == "chunk-101"
    assert citations[0]["page_number"] == 3
    # Page 99 was not in retrieved chunks, so it is omitted from structured citations


def test_graph_compilation_and_execution():
    """Verify complete graph compilation and execution with mocked components."""
    mock_gemini = MagicMock(spec=GeminiService)
    mock_gemini.is_configured = True
    mock_gemini.generate_text.return_value = {
        "success": True,
        "text": "Quantum computers use qubits [Page 2].",
        "model": "gemini-2.5-flash",
    }

    mock_tools = MagicMock(spec=DocumentAgentTools)
    mock_tools.total_chunks_count.return_value = 5
    mock_tools.search_documents.return_value = [
        SearchResultItem(
            chunk_id="chunk-q1",
            document_id="doc-quantum",
            filename="quantum.pdf",
            page_number=2,
            chunk_index=0,
            text="Quantum computing leverages superposition of qubits.",
            distance=0.15,
        )
    ]

    nodes = AgentNodes(gemini_service=mock_gemini, tools=mock_tools)
    graph = create_research_graph(nodes=nodes, checkpointer=False)

    initial_state: AgentState = {
        "conversation_id": "test-graph-conv",
        "document_id": None,
        "user_message": "What do quantum computers use?",
        "conversation_history": [],
    }

    final_state = graph.invoke(initial_state)
    assert final_state["workflow_status"] == "success"
    assert "qubits" in final_state["generated_answer"]
    assert len(final_state["citations"]) >= 1
    assert final_state["citations"][0]["chunk_id"] == "chunk-q1"
