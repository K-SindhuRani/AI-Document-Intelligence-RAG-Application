# AI Document Intelligence & Research Assistant - Architecture & Technical Design

## 1. System Overview

**AI Document Intelligence & Research Assistant** is an enterprise-grade document ingestion, indexing, and question-answering system. It leverages Retrieval-Augmented Generation (RAG) and agentic workflows to analyze complex PDF documents, extract structured and unstructured intelligence, and deliver grounded, cited responses using Google Gemini and ChromaDB.

---

## 2. Architecture Diagram

```mermaid
flowchart TD
    subgraph Client["Client Layer"]
        UI["React Frontend (Future Phase)"]
        CLI["CLI & Diagnostic Scripts"]
    end

    subgraph API["FastAPI Application Layer"]
        Main["FastAPI Entrypoint (backend/app/main.py)"]
        HealthRouter["Health Router (/health)"]
        GeminiRouter["Gemini Router (/api/v1/gemini)"]
        DocRouter["Document Router (/api/v1/documents)"]
        SearchRouter["Search Router (/api/v1/search)"]
        RAGRouter["RAG Router (/api/v1/rag)"]
        ChatRouter["Chat Agent Router (/api/v1/chat)"]
        Config["Configuration & Env (backend/app/config.py)"]
    end

    subgraph CoreServices["Services & RAG Pipeline Layer"]
        GeminiSvc["Gemini Service (google-genai SDK)"]
        PDFParser["PDF Parser & Loader (pypdf)"]
        TextCleaner["Text Cleaner (utils/text_cleaner.py)"]
        Splitter["Text Chunking (langchain-text-splitters)"]
        EmbedSvc["Embedding Service (gemini-embedding-2, 768-dim)"]
        VectorSvc["VectorStore Service (ChromaDB)"]
        DocSvc["Document Service (orchestrator)"]
        PromptTemplates["Prompt Assembly & Grounding (rag/prompt_templates.py)"]
        RAGSvc["RAG Service (rag_service.py)"]
        AgentEngine["LangGraph StateGraph Engine (agent/graph.py)"]
        AgentNodes["Agent Nodes & Routers (agent/nodes.py)"]
        AgentTools["Controlled Tools (agent/tools.py)"]
    end

    subgraph Storage["Storage & Persistence Layer"]
        FileStore["Raw PDFs (data/uploads/)"]
        ChromaStore["Vector Database (vectorstore/ — cosine distance)"]
        ConvStore["Conversation Sessions & Turns (data/conversations.db)"]
        CheckpointStore["LangGraph Checkpoint Saver (data/checkpoints.db)"]
        EnvFile[".env (Secure local credentials)"]
    end

    subgraph External["External Cloud Services"]
        GeminiCloud["Google Gemini API (gemini-2.5-flash / gemini-embedding-2)"]
    end

    %% Client → API
    UI --> Main
    CLI --> GeminiSvc

    %% API routing
    Main --> HealthRouter
    Main --> GeminiRouter
    Main --> DocRouter
    Main --> SearchRouter
    Main --> RAGRouter
    Main --> ChatRouter
    Main --> Config
    Config --> EnvFile

    %% Document upload & chunking (Phase 2)
    DocRouter --> DocSvc
    DocSvc --> PDFParser
    PDFParser --> TextCleaner
    TextCleaner --> Splitter
    PDFParser --> FileStore

    %% Indexing (Phase 3)
    DocSvc --> EmbedSvc
    EmbedSvc --> VectorSvc
    VectorSvc --> ChromaStore

    %% Search (Phase 3)
    SearchRouter --> EmbedSvc
    ChromaStore --> VectorSvc

    %% RAG Q&A (Phase 4)
    RAGRouter --> RAGSvc
    DocRouter --> RAGSvc
    RAGSvc --> EmbedSvc
    RAGSvc --> VectorSvc
    RAGSvc --> PromptTemplates
    RAGSvc --> GeminiSvc

    %% Agentic Chat (Phase 5)
    ChatRouter --> ConvStore
    ChatRouter --> AgentEngine
    AgentEngine --> CheckpointStore
    AgentEngine --> AgentNodes
    AgentNodes --> AgentTools
    AgentTools --> EmbedSvc
    AgentTools --> VectorSvc
    AgentNodes --> GeminiSvc

    %% Gemini LLM Cloud Calls
    GeminiRouter --> GeminiSvc
    AgentEngine --> GeminiSvc
    GeminiSvc --> GeminiCloud
    EmbedSvc --> GeminiCloud
```

---

## 3. RAG Pipeline Progression Plan

The project follows a phased engineering progression:

### ✅ Phase 1: Foundation — COMPLETE
- Virtual environment setup with Python 3.14.8.
- FastAPI backend scaffold with health checks and route modularity.
- Official `google-genai` SDK integration with masked credential diagnostics.
- Testing infrastructure (`pytest`, `TestClient`).
- Directory structure and `.gitignore` security guarantees.
- **Tests:** 4 passing

### ✅ Phase 2: PDF Ingestion & Chunking — COMPLETE (`backend/app/rag/`)
- PDF loading and multi-page text/metadata extraction via `pypdf`.
- Text cleaning: unicode normalization, hyphen repair, whitespace collapse (`utils/text_cleaner.py`).
- Semantic chunking with 200-char overlap using `langchain-text-splitters.RecursiveCharacterTextSplitter`.
- Full metadata attachment per chunk: `document_id`, `original_filename`, `page_number`, `chunk_index`, `total_chunks`.
- Graceful error handling: `EmptyPDFError`, `CorruptedPDFError`, `PasswordProtectedPDFError`.
- Scanned-PDF detection (no extractable text → `no_text_ocr_required` status).
- **Tests:** 16 passing

### ✅ Phase 3: Embeddings & Vector Storage — COMPLETE
- Dedicated `GeminiEmbeddingService` using `google-genai` SDK and `gemini-embedding-2` model.
- 768-dimensional output vectors; task-typed embedding: `RETRIEVAL_DOCUMENT` for indexing, `RETRIEVAL_QUERY` for search.
- Configurable batch embedding (default: 32 chunks/request) to manage API rate limits.
- Embedding dimension validation and finite-value assertion on every result.
- `VectorStoreService` with `chromadb.PersistentClient` persisted under `vectorstore/`.
- Collection `document_chunks` configured with cosine distance (`hnsw:space = cosine`).
- Controlled reindexing: delete-then-reinsert to prevent duplicate vectors.
- Document-scoped deletion: remove one document's vectors without touching others.
- API endpoints: `POST /{id}/index`, `GET /{id}/index-status`, `DELETE /{id}/index`, `POST /search`.
- **Tests:** 17 passing (7 embedding unit + 6 vectorstore unit + 2 indexing API + 2 search API)

### ✅ Phase 4: Retrieval & Grounded Generation — COMPLETE
- Grounded RAG orchestrator `RAGService` in `backend/app/services/rag_service.py`.
- Strict hallucination-prevention system prompt instructions in `backend/app/rag/prompt_templates.py`.
- Exact source citations with page numbers, filenames, chunk IDs, snippets, and distance scores.
- Document-scoped querying: `POST /api/v1/documents/{document_id}/ask`.
- Cross-document corpus querying: `POST /api/v1/rag/ask`.
- Graceful handling of unindexed documents (404), empty questions (422/400), unconfigured credentials (503), and quota exhaustion (429).
- **Tests:** 16 passing (9 service unit + 7 API integration, with full e2e upload-index-ask test)

### ✅ Phase 5: Agentic Workflows with LangGraph — COMPLETE
- Stateful multi-turn research assistant with LangGraph `StateGraph`.
- Modular nodes: `query_analyzer`, `query_decomposer`, `document_retriever`, `relevance_evaluator`, `controlled_retry`, `answer_generator`, `citation_validator`.
- Strict bounded iteration guarantee: max 1 retry loop via conditional edge `route_after_relevance`.
- Configurable relevance threshold (`RELEVANCE_DISTANCE_THRESHOLD`) aligned with ChromaDB cosine metric.
- Separation of concerns between graph execution checkpoints (`SqliteSaver` in `data/checkpoints.db`) and user conversation history (`ConversationStore` in `data/conversations.db`).
- Context window management: configurable history limits (`MAX_CONVERSATION_HISTORY_TURNS`).
- Anti-hallucination citation validation: cross-checks generated citations against retrieved candidate chunks.
- REST API endpoints: `POST /api/v1/chat`, `GET /api/v1/chat/{id}/history`, `DELETE /api/v1/chat/{id}`.
- **Tests:** 24 passing

### ✅ Phase 6: Frontend & RAG Evaluation Engine — COMPLETE
- **RAG Evaluation Engine**:
  - **Faithfulness Metric**: Decomposes answers into atomic claims using Gemini structured decomposition and verifies entailment against retrieved context. Accurately scores honest acknowledgments of missing info as 1.0.
  - **Answer Relevancy Metric**: Evaluates alignment, directness, and completeness of generated answers against user intent (0.0 to 1.0).
  - **Context Precision Metric**: Measures signal-to-noise ratio and relevance density of retrieved ChromaDB chunks.
  - **Composite Scoring & Benchmark Runner**: Automated golden test evaluation runner aggregating average metrics and pass/fail rates.
  - **Evaluation REST Endpoints**: `POST /api/v1/evaluation/evaluate` and `POST /api/v1/evaluation/benchmark`.
- **Modern Responsive React Frontend**:
  - **Vite 6 + React 18 + Tailwind CSS + Lucide Icons** single-page application.
  - **Document Manager**: Drag-and-drop / file picker upload, 10MB limit enforcement, ChromaDB indexing triggers, and real-time status badges.
  - **Chunk & Excerpt Inspector**: Master-detail chunk browser, page filter, keyword search, vectorstore metadata viewer, and citation format preview.
  - **Conversational Research Agent UI**: Multi-turn chat with thread management, LangGraph reasoning trace (sub-queries, retrieval count, latency), and clickable citation chips.
  - **RAG Evaluation Testbench**: Visual metric gauges, claim-by-claim verification breakdown (Supported vs Hallucination with evidence quotes), and golden benchmark executor.
- **Tests:** 10 evaluation tests (7 unit + 3 API integration). Total test suite: 87 passing tests.

---

## 4. Security & Access Control Principles

1. **Zero Secret Leakage**: The API key is loaded via Pydantic Settings into process memory. No endpoint or logger ever outputs the raw key.
2. **Git Hygiene**: `.env`, `.venv/`, `data/`, and `vectorstore/` are tracked by `.gitignore`.
3. **Graceful Degradation**: If the API key is not yet set, endpoints return informative HTTP 503 responses rather than unhandled exceptions or crashes.
4. **Current Single-User Scope**: In the current phase, the application operates in single-user research mode without authentication middleware.
5. **Multi-User Readiness**: The storage and conversation layers include a `user_id` parameter on all session records (`conversations` table), enabling seamless integration of JWT/OAuth authentication and tenant ownership checks in enterprise deployment without database schema migrations.
6. **Sandboxed Agent Permissions**: The agent is granted only strictly bounded and typed tools (`search_documents`, `get_document_information`, `retrieve_page_context`). The LLM has zero direct filesystem, shell, or raw database execution privileges.

