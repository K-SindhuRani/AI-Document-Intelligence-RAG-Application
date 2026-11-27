# AI Document Intelligence & Research Assistant

[![Python Version](https://img.shields.io/badge/python-3.14.8-blue.svg)](https://www.python.org/)
[![FastAPI](https://img.shields.io/badge/FastAPI-0.162.5-green.svg)](https://fastapi.tiangolo.com/)
[![Google GenAI SDK](https://img.shields.io/badge/Google%20GenAI%20SDK-3.2.0-orange.svg)](https://github.com/googleapis/python-genai)
[![ChromaDB](https://img.shields.io/badge/VectorDB-ChromaDB%201.5.9-purple.svg)](https://www.trychroma.com/)
[![License](https://img.shields.io/badge/license-MIT-blue.svg)](LICENSE)

An enterprise-ready AI Document Intelligence and Research Assistant powered by **Google Gemini**, **FastAPI**, **LangChain**, and **ChromaDB**. The platform extracts, indexes, and conducts grounded semantic analysis over complex PDF documents with exact source citations and conversational intelligence.

---

## 📋 Table of Contents

- [Project Objective](#-project-objective)
- [Architecture Overview](#-architecture-overview)
- [Technology Stack](#-technology-stack)
- [Project Structure](#-project-structure)
- [Features & Roadmap](#-features--roadmap)
- [Installation & Setup](#-installation--setup)
- [Gemini API Configuration](#-gemini-api-configuration)
- [Running the Application](#-running-the-application)
- [API Reference](#-api-reference)
- [Phase 3 — Gemini Embeddings & ChromaDB Vector Storage](#-phase-3--gemini-embeddings--chromadb-vector-storage)
- [Phase 4 — Grounded RAG Question Answering](#-phase-4--grounded-rag-question-answering)
- [Phase 5 — Agentic Workflows with LangGraph](#-phase-5--agentic-workflows-with-langgraph)
- [Phase 6 — Frontend SPA & RAG Evaluation Engine](#-phase-6--frontend-spa--rag-evaluation-engine)
- [Testing & Quality Assurance](#-testing--quality-assurance)

---

## 🎯 Project Objective

Modern research, financial, legal, and technical workflows require extracting actionable insights from large, complex PDF documents. Standard keyword search lacks semantic comprehension, and naive LLM prompting suffers from hallucinations and strict token limits.

**AI Document Intelligence** solves this through a modular Retrieval-Augmented Generation (RAG) and Agentic workflow:
1. Ingests and parses multi-page PDFs with text and layout awareness.
2. Generates high-density embeddings using Google's embedding models.
3. Indexes chunks into ChromaDB for high-precision vector search.
4. Synthesizes answers using Google Gemini (`gemini-2.5-flash`), strictly grounded in retrieved evidence with exact page citations.
5. Employs LangGraph for multi-turn research, iterative question-answering, and autonomous inquiry.

---

## 🏛️ Architecture Overview

```mermaid
flowchart LR
    PDF[("📄 PDF Files (data/)")] --> Parser["PDF Extraction (pypdf)"]
    Parser --> Chunking["Chunking (langchain-text-splitters)"]
    Chunking --> Embeddings["Embeddings Engine"]
    Embeddings --> ChromaDB[("🔍 ChromaDB (vectorstore/)")]
    UserQuery["👤 User Query"] --> API["FastAPI Backend"]
    API --> Retriever["Semantic Search & Context Retrieval"]
    ChromaDB --> Retriever
    Retriever --> PromptAssembly["Prompt Assembly + Context Grounding"]
    PromptAssembly --> Gemini["🤖 Google Gemini API (gemini-2.5-flash)"]
    Gemini --> CitedAnswer["📝 Answer with Citations & Page References"]
```

---

## 🛠️ Technology Stack

| Layer | Component | Version | Description |
|---|---|---|---|
| **Runtime** | Python | `3.14.8` | Modern high-performance Python environment |
| **LLM Provider** | Google Gemini API | `gemini-2.5-flash` | State-of-the-art multimodal reasoning model |
| **SDK** | `google-genai` | `3.2.0` | Official unified Google GenAI Python SDK |
| **Backend Framework** | FastAPI | `0.162.5` | Asynchronous, high-throughput REST API |
| **ASGI Server** | Uvicorn | `0.54.0` | Lightning-fast ASGI production web server |
| **Validation & Config** | Pydantic & Pydantic-Settings | `2.14.3` / `2.16.2` | Robust schema validation & typed environment management |
| **RAG & Agent Framework**| LangChain & LangGraph | `1.5.0` / `1.2.20` | Orchestration, chain composition, and stateful agent graph |
| **Vector Database** | ChromaDB | `1.5.9` | Embedded vector database with on-disk persistence |
| **Document Processing** | PyPDF | `7.0.1` | Fast, reliable multi-page PDF text and metadata extraction |
| **Frontend Framework** | React + Vite | `18.3.1` / `6.0.0` | High-performance SPA with modern ES module bundling |
| **UI Styling & Icons** | Tailwind CSS & Lucide | `3.4.17` / `0.468.0` | Dark-mode design system with responsive Lucide iconography |
| **RAG Evaluation** | Custom Eval Engine | `Native` | Faithfulness, Answer Relevancy, and Context Precision metrics |

---

## 📂 Project Structure

```
AI-Document-Intelligence/
├── backend/
│   ├── app/
│   │   ├── routes/              # FastAPI route controllers
│   │   │   ├── __init__.py
│   │   │   ├── health.py        # System health & liveness checks
│   │   │   └── gemini.py        # Gemini status and diagnostic tests
│   │   ├── services/            # Core business logic & integrations
│   │   │   ├── __init__.py
│   │   │   └── gemini_service.py# Google GenAI SDK wrapper & error handling
│   │   ├── rag/                 # RAG pipeline modules (ingest, chunk, embed)
│   │   │   └── __init__.py
│   │   ├── utils/               # Shared utilities and helpers
│   │   │   └── __init__.py
│   │   ├── config.py            # Typed settings and environment management
│   │   └── main.py              # Application entrypoint & middleware setup
│   ├── tests/                   # Automated test suite
│   │   ├── __init__.py
│   │   └── test_health.py       # Endpoint unit & integration tests
│   ├── requirements.txt         # Pinned production dependencies
│   └── test_gemini.py           # Standalone Gemini API connectivity script
├── data/                        # Local raw document storage (gitignored)
├── vectorstore/                 # Local ChromaDB vector data (gitignored)
├── docs/                        # Architectural specifications and diagrams
│   └── architecture.md
├── frontend/                    # React frontend workspace (Future Phase)
├── .env                         # Local secrets (never committed to Git)
├── .env.example                 # Template for required environment variables
├── .gitignore                   # Rigorous exclusion rules for keys & artifacts
├── pytest.ini                   # Pytest configuration
└── README.md                    # Comprehensive documentation
```

---

## 🚀 Features & Roadmap

- [x] **Core Architecture Scaffold**: Modular FastAPI layout adhering to clean architecture.
- [x] **Python 3.14 Compatibility**: Fully verified binary wheels and dependencies on Python 3.14.
- [x] **Google GenAI SDK Integration**: Unified `google-genai` integration with masked key diagnostics.
- [x] **Safe Secrets Management**: Automatic key masking, Pydantic settings, and strict Git hygiene.
- [x] **Health Check & Diagnostics**: Live health and status endpoints with graceful unconfigured states.
- [x] **Module 1 - PDF Upload & Extraction**: Multi-page text extraction with PyPDF, size validation, and path traversal guards.
- [x] **Module 2 - Text Chunking**: Recursive character splitting with metadata preservation (page numbers, chunk indices).
- [ ] **Module 3 - Gemini Embeddings**: Vector embedding generation via Google GenAI.
- [ ] **Module 4 - ChromaDB Indexing**: On-disk vector persistence and filtered similarity retrieval.
- [ ] **Module 5 - Semantic Search Engine**: Hybrid keyword + vector search ranking.
- [ ] **Module 6 - RAG Question Answering**: Grounded prompt engineering with strict hallucination guards.
- [ ] **Module 7 - Source Attribution**: Exact citation generation (file name, page number, context excerpt).
- [ ] **Module 8 - Conversational Memory**: Multi-turn dialogue handling with state tracking.
- [ ] **Module 9 - RAG Evaluation**: Automated evaluation pipeline (faithfulness, recall, precision).
- [ ] **Module 10 - React Frontend**: Document viewer, citation highlighter, and interactive chat interface.

---

## ⚙️ Installation & Setup

### Prerequisites
- Python **3.14.8** installed on your system.
- Git.

### 1. Clone & Enter Project
```bash
git clone <repository-url>
cd AI-Document-Intelligence
```

### 2. Create and Activate Virtual Environment
```bash
# Windows (PowerShell)
python -m venv .venv
.\.venv\Scripts\Activate.ps1

# Linux / macOS
python3 -m venv .venv
source .venv/bin/activate
```

### 3. Upgrade pip and Install Dependencies
```bash
python -m pip install --upgrade pip
pip install -r backend/requirements.txt
```

---

## 🔑 Gemini API Configuration

1. Obtain an API key from [Google AI Studio](https://aistudio.google.com/).
2. Copy the template to `.env`:
   ```bash
   # Windows (PowerShell)
   Copy-Item .env.example .env

   # Linux / macOS
   cp .env.example .env
   ```
3. Open `.env` in your local text editor and insert your key:
   ```ini
   GEMINI_API_KEY=AIzaSyYourActualKeyHere
   GEMINI_MODEL=gemini-2.5-flash
   ```
   > ⚠️ **SECURITY NOTICE**: Never paste your API key into chats, tickets, or public repositories. The `.env` file is permanently ignored in `.gitignore`.

4. Test your Gemini connection:
   ```bash
   python backend/test_gemini.py
   ```

---

## 🏃 Running the Application

### Start Backend Server
```bash
# From the project root
python -m uvicorn backend.app.main:app --host 0.0.0.0 --port 8000 --reload
```

The server will start on `http://127.0.0.1:8000`.

- **Interactive Swagger Docs**: [http://127.0.0.1:8000/docs](http://127.0.0.1:8000/docs)
- **ReDoc Documentation**: [http://127.0.0.1:8000/redoc](http://127.0.0.1:8000/redoc)

---

## 📡 API Reference

### 1. Root Information
- **`GET /`**
- Returns basic API status and navigation links.

### 2. Health Probe
- **`GET /health`**
- Returns server liveness, environment, active Python version, and Gemini configuration flag:
  ```json
  {
    "status": "healthy",
    "timestamp": "2026-11-13T07:02:14.830934+00:00",
    "environment": "development",
    "python_version": "3.14.8",
    "version": "0.1.0",
    "gemini_configured": false
  }
  ```

### 3. Gemini Model Status
- **`GET /api/v1/gemini/status`**
- Probes model availability and reports credential state (masked for safety).

### 4. Gemini Prompt Test
- **`POST /api/v1/gemini/test`**
- Request body:
  ```json
  {
    "prompt": "Explain RAG architecture in one sentence.",
    "model": "gemini-2.5-flash"
  }
  ```
- Response:
  ```json
  {
    "success": true,
    "model": "gemini-2.5-flash",
    "response_text": "Retrieval-Augmented Generation enhances LLM responses by retrieving relevant data from an external knowledge base before generating an answer."
  }
  ```

### 5. PDF Document Upload & Chunking (Phase 2)
- **`POST /api/v1/documents/upload`**
- **Content-Type**: `multipart/form-data`
- **Parameters**: `file` (Binary PDF file, max 10 MB)

#### Example Request (cURL)
```bash
curl -X POST "http://127.0.0.1:8000/api/v1/documents/upload" \
  -H "accept: application/json" \
  -H "Content-Type: multipart/form-data" \
  -F "file=@sample_report.pdf"
```

#### Example Request (Python)
```python
import requests

url = "http://127.0.0.1:8000/api/v1/documents/upload"
with open("sample_report.pdf", "rb") as f:
    response = requests.post(url, files={"file": ("sample_report.pdf", f, "application/pdf")})
print(response.json())
```

#### Example JSON Response
```json
{
  "document_id": "203d9b5b-e4b7-49c7-a449-443e94655276",
  "filename": "sample_report.pdf",
  "file_size_bytes": 1048576,
  "total_pages": 4,
  "total_chunks": 7,
  "extraction_status": "success",
  "message": "Successfully parsed 'sample_report.pdf' (4 page(s)) and generated 7 text chunk(s).",
  "chunk_previews": [
    {
      "chunk_index": 0,
      "page_number": 1,
      "char_count": 940,
      "preview_text": "Executive Summary: This document details the architectural specifications for the enterprise Document Intelligence platform..."
    },
    {
      "chunk_index": 1,
      "page_number": 1,
      "char_count": 820,
      "preview_text": "Methodology & Scope: The evaluation covers retrieval latency and precision across distributed vector stores..."
    }
  ],
  "metadata": {
    "storage_filename": "203d9b5b-e4b7-49c7-a449-443e94655276_sample_report.pdf",
    "chunk_size": 1000,
    "chunk_overlap": 200,
    "has_extractable_text": true
  }
}
```

---

## 📄 Document Processing & Chunking Workflow

```mermaid
flowchart TD
    ClientUpload["1. Client Uploads PDF (Multipart/Form-Data)"] --> Validation{"2. Security & Format Validation"}
    Validation -->|"Extension != .pdf / Magic != %PDF-"| Reject400["Reject: 400 Bad Request"]
    Validation -->|"Size > 10 MB"| Reject413["Reject: 413 Payload Too Large"]
    Validation -->|"Valid PDF"| SafeStore["3. Safe Local Storage (data/uploads/{uuid}_{safe_name})"]
    SafeStore --> PyPDF["4. Page-by-Page Extraction (pypdf.PdfReader)"]
    PyPDF --> Encrypted{"Is Encrypted?"}
    Encrypted -->|"Password Protected"| Reject422["Reject: 422 Unprocessable Entity"]
    Encrypted -->|"Decrypted / Unencrypted"| Clean["5. Text Normalization & Cleaning"]
    Clean --> Split["6. Recursive Character Chunking (LangChain)"]
    Split --> Meta["7. Metadata Attachment (document_id, page_number, chunk_index)"]
    Meta --> StatusCheck{"Chunks > 0?"}
    StatusCheck -->|"Yes"| Success["Status: 'success' + Previews"]
    StatusCheck -->|"No"| Scanned["Status: 'no_text_ocr_required' (Scanned image warning)"]
```

### Chunking Strategy & Page-Level Traceability
To ensure 100% accurate source citations in future RAG generation:
1. **Per-Page Boundary Enforcement**: The document splitter splits text page-by-page. Chunks never blend text across page boundaries without explicit tracking.
2. **Recursive Splitting**: Uses LangChain's `RecursiveCharacterTextSplitter` with separators `["\n\n", "\n", " ", ""]` to preserve paragraph and sentence structure.
3. **Configurable Geometry**: Default chunk size of `1,000` characters with a `200` character sliding overlap to preserve context across chunks.
4. **Metadata Preservation**: Every chunk carries `document_id`, `original_filename`, `page_number`, `chunk_index`, and `total_chunks`.

### Known Limitations
- **Scanned / Image-Only PDFs**: PDFs containing only raster images without an embedded text layer yield 0 chunks. The system gracefully reports `no_text_ocr_required` indicating OCR is needed. OCR support will be integrated in a future phase.
- **Password-Protected PDFs**: Encrypted documents without blank passwords are automatically rejected with HTTP 422. Please remove PDF passwords prior to upload.

---

## 🧠 Phase 3 — Gemini Embeddings & ChromaDB Vector Storage

Phase 3 adds semantic understanding to the pipeline. After uploading a PDF, you can now **embed its chunks into a persistent vector database** and perform **semantic similarity search** over document content.

### How It Works

```mermaid
flowchart LR
    Chunks["📦 Text Chunks\n(from Phase 2)"] --> EmbeddingService["Gemini Embedding Service\n(gemini-embedding-2, 768-dim)"]
    EmbeddingService --> ChromaDB[("🔍 ChromaDB\n(vectorstore/, cosine distance)")]
    UserQuery["👤 User Query"] --> QueryEmbed["Embed Query\n(RETRIEVAL_QUERY task)"]
    QueryEmbed --> ChromaDB
    ChromaDB --> TopK["Top-K Similar Chunks\n(ranked by cosine similarity)"]
    TopK --> Response["JSON Search Response\nwith chunk text + page metadata"]
```

**Key design decisions:**
- **Model**: `gemini-embedding-2` with 768-dimensional output vectors — the current stable Google embedding model.
- **Task types**: `RETRIEVAL_DOCUMENT` when indexing chunks; `RETRIEVAL_QUERY` when embedding a user query. These produce embeddings tuned for asymmetric search.
- **Distance metric**: Cosine similarity (lower raw ChromaDB distance = more similar). ChromaDB metadata key: `hnsw:space = cosine`.
- **Reindexing safety**: Re-posting to `/{document_id}/index` deletes old vectors first to prevent duplicate entries.
- **Model isolation**: Never mix embeddings from different models in the same collection. If the model changes, all documents must be re-embedded (delete collection and re-index).
- **Batching**: Chunks are embedded in configurable batches (default: 32) to stay within API rate limits.

---

### Phase 3 API Endpoints

#### 1. Index a Document
**`POST /api/v1/documents/{document_id}/index`**

Embeds all text chunks from a previously uploaded PDF and stores them in ChromaDB.

```bash
curl -X POST "http://127.0.0.1:8000/api/v1/documents/203d9b5b-e4b7-49c7-a449-443e94655276/index"
```

**Example Response:**
```json
{
  "document_id": "203d9b5b-e4b7-49c7-a449-443e94655276",
  "filename": "sample_report.pdf",
  "total_chunks_indexed": 7,
  "embedding_model": "gemini-embedding-2",
  "embedding_dimension": 768,
  "status": "indexed",
  "message": "Successfully indexed 7 chunks for document '203d9b5b-e4b7-49c7-a449-443e94655276'."
}
```

---

#### 2. Check Index Status
**`GET /api/v1/documents/{document_id}/index-status`**

Returns whether a document's chunks are currently stored in ChromaDB.

```bash
curl "http://127.0.0.1:8000/api/v1/documents/203d9b5b-e4b7-49c7-a449-443e94655276/index-status"
```

**Example Response:**
```json
{
  "document_id": "203d9b5b-e4b7-49c7-a449-443e94655276",
  "is_indexed": true,
  "total_chunks": 7,
  "embedding_model": "gemini-embedding-2",
  "collection_name": "document_chunks"
}
```

---

#### 3. Delete Document Vectors
**`DELETE /api/v1/documents/{document_id}/index`**

Removes all embeddings for a specific document from ChromaDB without affecting other documents.

```bash
curl -X DELETE "http://127.0.0.1:8000/api/v1/documents/203d9b5b-e4b7-49c7-a449-443e94655276/index"
```

**Example Response:**
```json
{
  "document_id": "203d9b5b-e4b7-49c7-a449-443e94655276",
  "deleted_chunks": 7,
  "status": "deleted",
  "message": "Deleted 7 chunks for document '203d9b5b-e4b7-49c7-a449-443e94655276'."
}
```

---

#### 4. Semantic Search
**`POST /api/v1/search`**

Embeds a user query and retrieves the top-K most semantically similar document chunks from ChromaDB. Optionally filter by `document_id`.

```bash
curl -X POST "http://127.0.0.1:8000/api/v1/search" \
  -H "Content-Type: application/json" \
  -d '{
    "query": "What are the main findings of the executive summary?",
    "top_k": 5,
    "document_id": "203d9b5b-e4b7-49c7-a449-443e94655276"
  }'
```

**Request Body:**

| Field | Type | Required | Default | Description |
|---|---|---|---|---|
| `query` | `string` | ✅ Yes | — | Natural language search query (1–2000 chars) |
| `top_k` | `integer` | No | `5` | Number of top results to return (1–20) |
| `document_id` | `string` | No | `null` | Filter results to a specific document |

**Example Response:**
```json
{
  "query": "What are the main findings of the executive summary?",
  "top_k": 5,
  "document_id": "203d9b5b-e4b7-49c7-a449-443e94655276",
  "total_results": 3,
  "results": [
    {
      "chunk_id": "203d9b5b-chunk-0-page-1",
      "text": "Executive Summary: This document details the architectural specifications for the enterprise Document Intelligence platform...",
      "document_id": "203d9b5b-e4b7-49c7-a449-443e94655276",
      "filename": "sample_report.pdf",
      "page_number": 1,
      "chunk_index": 0,
      "total_chunks": 7,
      "distance": 0.142
    },
    {
      "chunk_id": "203d9b5b-chunk-1-page-1",
      "text": "Methodology & Scope: The evaluation covers retrieval latency and precision across distributed vector stores...",
      "document_id": "203d9b5b-e4b7-49c7-a449-443e94655276",
      "filename": "sample_report.pdf",
      "page_number": 1,
      "chunk_index": 1,
      "total_chunks": 7,
      "distance": 0.267
    }
  ]
}
```

> [!NOTE]
> `distance` is ChromaDB's raw cosine distance: **0.0 = identical**, **2.0 = perfectly opposite**. Lower values indicate higher semantic relevance.

---

### End-to-End Workflow (Phase 1 → 3)

```mermaid
flowchart TD
    Upload["POST /api/v1/documents/upload\n📎 PDF file"] --> Extracted["Text extracted, chunks created\n(document_id returned)"]
    Extracted --> Index["POST /api/v1/documents/{id}/index\n🔢 Embed chunks → ChromaDB"]
    Index --> Status["GET /api/v1/documents/{id}/index-status\n✅ Verify indexing"]
    Status --> Search["POST /api/v1/search\n🔍 Semantic query"]
    Search --> Results["Ranked chunks with page metadata\n(ready for Phase 4 LLM synthesis)"]
```

---

### ChromaDB Persistence & Restart Safety

ChromaDB stores its data on disk in `vectorstore/`. When the FastAPI server restarts, all previously indexed document vectors remain fully available — no re-indexing is required.

> [!IMPORTANT]
> **Changing the embedding model** invalidates all existing vectors. If you switch from `gemini-embedding-2` or change `EMBEDDING_DIMENSION`, you must delete the entire ChromaDB collection and re-index all documents. The system stores the embedding model name in collection metadata to help detect this.

---

### Phase 3 Known Limitations

| Limitation | Detail |
|---|---|
| **No LLM answer synthesis** | Phase 3 retrieves semantically relevant chunks but does not yet generate an answer. This is Phase 4. |
| **10 MB PDF upload cap** | Configurable via `MAX_UPLOAD_SIZE_BYTES` in `.env`. |
| **Scanned PDFs** | PDFs with no embedded text layer cannot be chunked or indexed. OCR is not yet implemented. |
| **Single-node ChromaDB** | No distributed vector search. Suitable for research/development workloads. |
| **API rate limits** | Embedding generation depends on your Gemini API quota. Batching (default: 32 chunks/request) reduces call volume. |

---

## 🎯 Phase 4 — Grounded RAG Question Answering

Phase 4 completes the core Retrieval-Augmented Generation (RAG) synthesis loop. Users can submit natural language questions across all indexed documents or target a specific document. The system retrieves the most semantically relevant chunks from ChromaDB, constructs a hallucination-resistant prompt, and leverages **Google Gemini 2.5 Flash** to synthesize an accurate, fact-grounded response with exact page citations.

### RAG Pipeline Flow

```mermaid
flowchart TD
    User["👤 User Question"] --> QueryEmbed["1. Gemini Embeddings Engine\n(task: RETRIEVAL_QUERY)"]
    QueryEmbed --> VectorStore["2. ChromaDB Vector Store\n(Cosine Distance Search, optional document_id filter)"]
    VectorStore --> TopChunks["3. Top-K Relevant Document Chunks\n(with Page Numbers & Chunk IDs)"]
    TopChunks --> PromptAssembly["4. Prompt Assembly & Context Grounding\n(Enforcing Zero Hallucination Rules)"]
    PromptAssembly --> Gemini["5. Google Gemini 2.5 Flash\n(Synthesis with Inline [Page X] Citations)"]
    Gemini --> StructuredResponse["6. Structured RAG Response\n(Answer + Citation Metadata Array)"]
```

### Strict Grounding & Anti-Hallucination Guarantees
1. **Zero External Knowledge**: The system instruction strictly commands Gemini to draw conclusions solely from the supplied context blocks.
2. **Explicit Insufficient Evidence Fallback**: If the retrieved document chunks lack the necessary facts to answer the question, Gemini explicitly states:
   `"The provided document(s) do not contain sufficient information to answer this question."`
3. **Mandatory Citations**: Every substantive claim must feature a bracketed source reference, e.g., `[Doc: report.pdf, Page 3]` or `[Page 3]`.
4. **Structured Attributions**: The API returns an array of structured `citations` containing the original filename, exact page number, chunk index, text snippet, and vector cosine distance.

---

### Phase 4 API Endpoints

#### 1. Ask Across All Indexed Documents
**`POST /api/v1/rag/ask`**

Answers a natural language question searching across all indexed documents in ChromaDB (or a specific document if `document_id` is supplied in the request body).

**Request Body:**
```json
{
  "question": "What are the primary operational risks identified in the financial audit?",
  "top_k": 5,
  "temperature": 0.2
}
```

**Example Response:**
```json
{
  "question": "What are the primary operational risks identified in the financial audit?",
  "answer": "The primary operational risks identified are supply chain volatility and outdated legacy IT infrastructure [Doc: audit_report.pdf, Page 4]. In addition, regulatory compliance overhead in European divisions increased operational friction [Doc: audit_report.pdf, Page 7].",
  "document_id": null,
  "model": "gemini-2.5-flash",
  "grounded": true,
  "total_sources": 2,
  "citations": [
    {
      "chunk_id": "9b1deb4d-chunk-3-page-4",
      "document_id": "9b1deb4d-3b7d-4bad-9bdd-2b0d7b3dcb6d",
      "filename": "audit_report.pdf",
      "page_number": 4,
      "chunk_index": 3,
      "snippet": "Operational Risk Assessment: Supply chain disruption and technical debt in core infrastructure represent the most acute threats to quarterly continuity...",
      "distance": 0.142
    },
    {
      "chunk_id": "9b1deb4d-chunk-6-page-7",
      "document_id": "9b1deb4d-3b7d-4bad-9bdd-2b0d7b3dcb6d",
      "filename": "audit_report.pdf",
      "page_number": 7,
      "chunk_index": 6,
      "snippet": "Cross-border regulatory requirements in EU jurisdictions increased administrative overhead by 22%...",
      "distance": 0.218
    }
  ],
  "processing_time_seconds": 0.6281
}
```

---

#### 2. Ask About a Specific Document
**`POST /api/v1/documents/{document_id}/ask`**

Convenience endpoint specifically scoped to a target document UUID.

**Example Request:**
```bash
curl -X POST "http://127.0.0.1:8000/api/v1/documents/203d9b5b-e4b7-49c7-a449-443e94655276/ask" \
  -H "Content-Type: application/json" \
  -d '{
    "question": "What recommendations does the executive summary make?",
    "top_k": 4,
    "temperature": 0.1
  }'
```

**Example Response:**
```json
{
  "question": "What recommendations does the executive summary make?",
  "answer": "The executive summary recommends migrating on-premise compute nodes to a managed hybrid cloud architecture and establishing an automated zero-trust authorization pipeline [Page 1].",
  "document_id": "203d9b5b-e4b7-49c7-a449-443e94655276",
  "model": "gemini-2.5-flash",
  "grounded": true,
  "total_sources": 1,
  "citations": [
    {
      "chunk_id": "203d9b5b-chunk-0-page-1",
      "document_id": "203d9b5b-e4b7-49c7-a449-443e94655276",
      "filename": "cloud_migration_brief.pdf",
      "page_number": 1,
      "chunk_index": 0,
      "snippet": "Recommendations: Priority one is migrating legacy servers to hybrid cloud infrastructure...",
      "distance": 0.098
    }
  ],
  "processing_time_seconds": 0.4912
}
```

---

---

## 🤖 Phase 5 — Agentic Workflows with LangGraph

Phase 5 elevates the platform from standard one-shot RAG retrieval to a **stateful, multi-turn conversational research assistant** governed by **LangGraph**. Instead of naively matching raw query text, the agent analyzes conversational context, decomposes multifaceted inquiries, validates evidence sufficiency with distance thresholds, triggers controlled retries when needed, synthesizes answers grounded strictly in retrieved chunks, and eliminates citation hallucinations.

### What is LangGraph & Why is it Used?
- **Beyond Linear Chains**: Conventional RAG chains execute rigid steps sequentially without self-reflection. LangGraph models reasoning as a **cyclic, stateful graph** with conditional branching.
- **Controlled Agentic Cycles**: If retrieved document evidence is insufficient, the agent can retry with relaxed or reformulated queries while strictly enforcing bounded iterations to prevent infinite loops.
- **Multi-Turn Context Awareness**: In conversational dialogues, follow-up questions often contain pronouns ("it", "they", "that section"). The agent resolves conversational referents into self-contained search intents before querying ChromaDB.

---

### LangGraph Agent Architecture

```mermaid
flowchart TD
    Start([__start__]) --> QueryAnalyzer["1. Query Analyzer Node\n(Detects follow-up vs. new; resolves pronouns with recent context)"]
    QueryAnalyzer --> QueryDecomposer["2. Query Decomposer Node\n(Splits complex/comparative inquiries into 2-3 focused sub-queries)"]
    QueryDecomposer --> DocumentRetriever["3. Document Retriever Node\n(Executes search_documents tool across ChromaDB)"]
    DocumentRetriever --> RelevanceEvaluator["4. Relevance Evaluator Node\n(Evaluates chunk distance against RELEVANCE_DISTANCE_THRESHOLD)"]
    
    RelevanceEvaluator -->|Insufficient & retry_count < 1| ControlledRetry["5. Controlled Retry Node\n(Broadens search terms; max 1 loop guarantee)"]
    ControlledRetry --> RelevanceEvaluator
    
    RelevanceEvaluator -->|Sufficient OR retry_count >= 1| AnswerGenerator["6. Answer Generator Node\n(Gemini 2.5 Flash grounded synthesis)"]
    AnswerGenerator --> CitationValidator["7. Citation Validator Node\n(Cross-checks cited [Doc, Page] against actual chunk IDs)"]
    CitationValidator --> End([__end__])
```

---

### Graph Nodes & Responsibilities

| Node | Responsibility | Reused Service / Mechanism |
|---|---|---|
| **`query_analyzer`** | Identifies follow-up questions vs. new queries. Contextualizes pronouns using recent conversation history (configurable limit: `MAX_CONVERSATION_HISTORY_TURNS`). | `GeminiService.generate_text()` |
| **`query_decomposer`** | Identifies multifaceted inquiries and decomposes them into focused sub-queries. Simple queries remain intact without added overhead. | `GeminiService.generate_text()` |
| **`document_retriever`** | Queries ChromaDB for each decomposed query, deduplicates chunks by `chunk_id`, and retains exact page/document metadata. | `DocumentAgentTools.search_documents()` |
| **`relevance_evaluator`** | Checks candidate chunk cosine distances against `RELEVANCE_DISTANCE_THRESHOLD` (default: `0.75`). | VectorStoreService & Cosine Metric |
| **`controlled_retry`** | Expands search scope if evidence is inadequate. Strictly bounded to **1 retry iteration** to guarantee finite execution. | `DocumentAgentTools` |
| **`answer_generator`** | Synthesizes answers based solely on retrieved chunks. Returns explicit fallback if evidence remains missing. | `GeminiService` + `RAG_SYSTEM_INSTRUCTION` |
| **`citation_validator`** | Cross-validates generated citations against candidate chunks, removing references to pages or documents that were never retrieved. | Deterministic attribution matcher |

---

### Dual-Persistence & Security Architecture

1. **Separation of Responsibilities**:
   - **`SqliteSaver` (`BaseCheckpointSaver`)**: Persists LangGraph's internal graph execution state, channel versions, and pending writes in `data/checkpoints.db`.
   - **`ConversationStore`**: Persists user-facing session metadata, turn sequences, and citations in `data/conversations.db`.
2. **Crash & Restart Persistence**: Both conversation sessions and graph checkpoints survive application restarts.
3. **Conversation Isolation**: All queries enforce strict `WHERE conversation_id = ?` scoping to prevent cross-dialogue leakage.
4. **Tenant Security Scope**: Designed with an explicit `user_id` parameter on conversations to support multi-tenant authorization when user authentication is introduced.

---

### Phase 5 API Endpoints

#### 1. Multi-Turn Conversational Chat
**`POST /api/v1/chat`**

Send a message to the LangGraph research assistant. Provide an existing `conversation_id` to continue a dialogue, or omit it to start a new session.

**Request Body:**
```json
{
  "message": "What were the primary revenue drivers in Q3?",
  "conversation_id": "optional-uuid-here",
  "document_id": "optional-document-filter"
}
```

**Example Response:**
```json
{
  "conversation_id": "e2f1a6b0-4c3e-4b77-98fa-123456789abc",
  "answer": "Primary revenue drivers in Q3 were enterprise SaaS expansions, which grew by 34% year-over-year [Doc: financial_report.pdf, Page 2]. Hardware shipments declined slightly due to supply chain friction [Page 5].",
  "document_id": null,
  "source_citations": [
    {
      "chunk_id": "e2f1a6b0-chunk-1-page-2",
      "document_id": "e2f1a6b0-4c3e-4b77-98fa-123456789abc",
      "filename": "financial_report.pdf",
      "page_number": 2,
      "chunk_index": 1,
      "snippet": "SaaS recurring revenue grew 34% driven by enterprise Tier-1 expansion...",
      "distance": 0.118
    }
  ],
  "retrieved_chunks_summary": {
    "total_retrieved": 5,
    "distinct_documents": 1,
    "pages_covered": [2, 5]
  },
  "workflow_status": "success",
  "intent": "new_question",
  "search_queries": [
    "What were the primary revenue drivers in Q3?"
  ],
  "processing_time_seconds": 0.8124
}
```

---

#### 2. Get Conversation Message History
**`GET /api/v1/chat/{conversation_id}/history`**

Retrieves the chronological list of user and assistant messages with structured citations.

**Example Response:**
```json
{
  "conversation_id": "e2f1a6b0-4c3e-4b77-98fa-123456789abc",
  "document_id": null,
  "total_messages": 2,
  "messages": [
    {
      "id": 1,
      "role": "user",
      "content": "What were the primary revenue drivers in Q3?",
      "citations": [],
      "created_at": "2026-11-16T14:40:00Z"
    },
    {
      "id": 2,
      "role": "assistant",
      "content": "Primary revenue drivers in Q3 were enterprise SaaS expansions...",
      "citations": [...],
      "created_at": "2026-11-16T14:40:01Z"
    }
  ]
}
```

---

#### 3. Delete Conversation & Checkpoint Memory
**`DELETE /api/v1/chat/{conversation_id}`**

Wipes the conversation session, message turns, and all LangGraph checkpoint state from disk.

**Example Response:**
```json
{
  "conversation_id": "e2f1a6b0-4c3e-4b77-98fa-123456789abc",
  "deleted": true,
  "message": "Conversation 'e2f1a6b0-4c3e-4b77-98fa-123456789abc' and all associated checkpoints were successfully deleted."
}
```

---

## 📊 Phase 6 — Frontend SPA & RAG Evaluation Engine

Phase 6 introduces a production-ready single-page React frontend and an automated RAG evaluation framework.

### 1. RAG Evaluation Framework
Guarantees anti-hallucination guardrails and quantifies retrieval quality via the RAG Triad:
- **Faithfulness (Hallucination Detection)**: Extracts atomic assertions from generated answers and verifies entailment against retrieved context chunks using Google Gemini. Refusals ("I do not have sufficient information...") correctly receive a score of 1.0.
- **Answer Relevancy**: Computes directional alignment and semantic completeness of generated responses relative to the user's question (0.0 to 1.0).
- **Context Precision**: Evaluates the signal-to-noise ratio in retrieved ChromaDB chunks, penalizing irrelevant distractors.
- **Automated Benchmark Runner**: Executes standardized golden question-answer test suites, computing aggregated averages and pass/fail thresholds.

#### Phase 6 Evaluation Endpoints:
- `POST /api/v1/evaluation/evaluate`: Evaluates arbitrary question, answer, and contexts.
- `POST /api/v1/evaluation/benchmark`: Runs batch test cases or default golden benchmark suite.

### 2. React Single-Page Application (`frontend/`)
Built with Vite 6, React 18, Tailwind CSS, and Lucide Icons:
- **Document Manager**: Upload PDFs with client/server 10MB limits, trigger ChromaDB indexing, and inspect chunk metadata.
- **Master-Detail Chunk Inspector**: Browse text chunks by page, filter by keyword, and inspect vectorstore metadata.
- **Conversational Research Agent UI**: Multi-turn chat with thread management, LangGraph reasoning trace (decomposed sub-queries, retrieval stats, latency), and interactive citation chips.
- **RAG Evaluation Testbench**: Interactive playground with preset cases (Grounded, Hallucinated, Refusal), visual score gauges, and claim-by-claim verification breakdowns.

#### Running the Frontend:
```bash
cd frontend
npm install
npm run dev
```
Access the application at `http://localhost:3000`.

---

## 🧪 Testing & Quality Assurance

Run the automated test suite with `pytest`:
```bash
pytest
```

Run test suite with verbose output:
```bash
pytest -v
```

**Current test coverage (88 tests, 0 failures):**

| Test Module | Tests | Description |
|---|---|---|
| `test_health.py` | 4 | System health & Gemini diagnostics |
| `test_document_processing.py` | 16 | PDF upload, PyPDF extraction, text chunking, edge cases |
| `test_embedding_service.py` | 7 | Gemini Embedding 2 batching, validation, error handling |
| `test_vectorstore_service.py` | 6 | ChromaDB vector storage, search, reindexing, deletion |
| `test_document_indexing_api.py` | 3 | Document index/status/delete & list/chunk API endpoints |
| `test_search_api.py` | 2 | Semantic search API integration |
| `test_rag_service.py` | 9 | Grounded RAG synthesis, prompt templates, citation mapping |
| `test_rag_api.py` | 7 | Document & corpus Q&A endpoints |
| `test_agent_checkpoint.py` | 4 | SQLite LangGraph checkpoint persistence, isolation, restart recovery |
| `test_conversation_memory.py` | 5 | Multi-turn conversation store, history limiting, session isolation |
| `test_agent_graph.py` | 9 | Query decomposition, follow-up rewriting, relevance bounds, citation validation |
| `test_chat_api.py` | 6 | Multi-turn chat API, document-filtered chat, history & delete endpoints |
| `test_evaluation_service.py` | 7 | Faithfulness, Relevancy, Precision, and Composite Benchmark evaluation |
| `test_evaluation_api.py` | 3 | RAG evaluation and benchmark REST endpoints |
| **Total** | **88** | ✅ All passing (100% pass rate) |

> [!NOTE]
> All automated tests mock external Gemini API calls and execute against temporary isolated databases (`tmp_path`), guaranteeing deterministic and zero-cost CI execution.

