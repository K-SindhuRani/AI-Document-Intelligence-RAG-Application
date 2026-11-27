"""LangGraph Research Agent Workflow Definition.

Assembles nodes, conditional routing, bounds retry loops, and integrates SQLite checkpointer.
"""

import logging
from typing import Optional
from langgraph.graph import StateGraph, START, END

from backend.app.agent.checkpoint import SqliteSaver
from backend.app.agent.nodes import AgentNodes
from backend.app.agent.state import AgentState
from backend.app.config import get_settings, Settings

logger = logging.getLogger(__name__)


def route_after_relevance(state: AgentState) -> str:
    """Conditional router based on relevance status and bounded retry limit."""
    status = state.get("relevance_status", "insufficient")
    retry_count = state.get("retry_count", 0)

    # If the collection is empty, proceed directly to answer generator to return message
    if status == "no_documents":
        return "generate"

    # If insufficient and within retry allowance (max 1 retry), attempt controlled retry
    if status == "insufficient" and retry_count < 1:
        return "retry"

    return "generate"


def create_research_graph(
    nodes: Optional[AgentNodes] = None,
    checkpointer: Optional[SqliteSaver] = None,
    settings: Optional[Settings] = None,
):
    """Construct and compile the stateful research agent graph."""
    current_settings = settings or get_settings()
    node_handlers = nodes or AgentNodes(settings=current_settings)

    workflow = StateGraph(AgentState)

    # 1. Register workflow nodes
    workflow.add_node("query_analyzer", node_handlers.query_analyzer_node)
    workflow.add_node("query_decomposer", node_handlers.query_decomposer_node)
    workflow.add_node("document_retriever", node_handlers.document_retriever_node)
    workflow.add_node("relevance_evaluator", node_handlers.relevance_evaluator_node)
    workflow.add_node("controlled_retry", node_handlers.controlled_retry_node)
    workflow.add_node("answer_generator", node_handlers.answer_generator_node)
    workflow.add_node("citation_validator", node_handlers.citation_validator_node)

    # 2. Add structural and conditional edges
    workflow.add_edge(START, "query_analyzer")
    workflow.add_edge("query_analyzer", "query_decomposer")
    workflow.add_edge("query_decomposer", "document_retriever")
    workflow.add_edge("document_retriever", "relevance_evaluator")

    workflow.add_conditional_edges(
        "relevance_evaluator",
        route_after_relevance,
        {
            "retry": "controlled_retry",
            "generate": "answer_generator",
        },
    )

    # From retry, re-evaluate relevance with updated chunks
    workflow.add_edge("controlled_retry", "relevance_evaluator")

    # From generation to citation validation and end
    workflow.add_edge("answer_generator", "citation_validator")
    workflow.add_edge("citation_validator", END)

    # 3. Compile with persistent checkpointer
    if checkpointer is False:
        return workflow.compile()
    if checkpointer is not None:
        return workflow.compile(checkpointer=checkpointer)

    saver = SqliteSaver(current_settings.checkpoint_db_path)
    return workflow.compile(checkpointer=saver)


def get_research_graph():
    """Dependency injection provider for compiled research graph."""
    return create_research_graph()
