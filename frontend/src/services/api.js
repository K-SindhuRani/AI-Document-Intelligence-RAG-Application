/**
 * API Client Service for AI Document Intelligence Backend.
 * In local dev: uses Vite proxy (relative paths, no env var needed).
 * In production (Render): uses VITE_API_URL env var set at build time.
 */

// In production VITE_API_URL is injected by Render at build time.
// In local dev it is undefined, so we fall back to relative paths (Vite proxy handles it).
const _rawOrigin = (import.meta.env.VITE_API_URL || '').trim().replace(/\/+$/, '');
const _origin =
  _rawOrigin && !/^https?:\/\//i.test(_rawOrigin) ? `https://${_rawOrigin}` : _rawOrigin;
const API_BASE = `${_origin}/api/v1`;
const HEALTH_BASE = _origin;

async function handleResponse(response) {
  if (!response.ok) {
    let errorDetail = `HTTP ${response.status}: ${response.statusText}`;
    try {
      const errJson = await response.json();
      if (errJson.detail) {
        if (typeof errJson.detail === 'string') {
          errorDetail = errJson.detail;
        } else if (errJson.detail.message) {
          errorDetail = errJson.detail.message;
        } else if (Array.isArray(errJson.detail)) {
          errorDetail = errJson.detail
            .map((e) => {
              const field = e.loc ? e.loc[e.loc.length - 1] : '';
              const rawMsg = e.msg || e.message || 'Invalid value';
              return field && field !== 'body' ? `${field}: ${rawMsg}` : rawMsg;
            })
            .join('; ');
        }
      } else if (errJson.message) {
        errorDetail = errJson.message;
      } else if (errJson.error) {
        errorDetail = typeof errJson.error === 'string' ? errJson.error : JSON.stringify(errJson.error);
      }
    } catch {
      // Ignore json parse error for non-json responses
    }
    const err = new Error(errorDetail);
    err.status = response.status;
    throw err;
  }
  return response.json();
}

// System Health & Diagnostics
export async function fetchSystemHealth() {
  const res = await fetch(`${HEALTH_BASE}/health`);
  return handleResponse(res);
}

export async function fetchGeminiStatus() {
  const res = await fetch(`${API_BASE}/gemini/status`);
  return handleResponse(res);
}

// Document Management
export async function fetchDocuments(search = '') {
  const queryParam = search && search.trim() ? `?search=${encodeURIComponent(search.trim())}` : '';
  const res = await fetch(`${API_BASE}/documents${queryParam}`);
  return handleResponse(res);
}

export async function uploadDocument(file) {
  const formData = new FormData();
  formData.append('file', file);
  const res = await fetch(`${API_BASE}/documents/upload`, {
    method: 'POST',
    body: formData,
  });
  return handleResponse(res);
}

export async function indexDocument(documentId) {
  const res = await fetch(`${API_BASE}/documents/${encodeURIComponent(documentId)}/index`, {
    method: 'POST',
  });
  return handleResponse(res);
}

export async function fetchDocumentChunks(documentId) {
  const res = await fetch(`${API_BASE}/documents/${encodeURIComponent(documentId)}/chunks`);
  return handleResponse(res);
}

export async function fetchIndexStatus(documentId) {
  const res = await fetch(`${API_BASE}/documents/${encodeURIComponent(documentId)}/index-status`);
  return handleResponse(res);
}

export async function deleteDocumentIndex(documentId) {
  const res = await fetch(`${API_BASE}/documents/${encodeURIComponent(documentId)}/index`, {
    method: 'DELETE',
  });
  return handleResponse(res);
}

export async function deleteDocument(documentId) {
  return deleteDocumentIndex(documentId);
}

// Semantic Search
export async function searchCorpus(query, documentId = null, topK = 5) {
  const res = await fetch(`${API_BASE}/search`, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({
      query,
      document_id: documentId || null,
      top_k: topK,
    }),
  });
  return handleResponse(res);
}

// One-Shot RAG Q&A
export async function askRAG(question, documentId = null, topK = 5, temperature = 0.2) {
  const res = await fetch(`${API_BASE}/rag/ask`, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({
      question,
      document_id: documentId || null,
      top_k: topK,
      temperature,
    }),
  });
  return handleResponse(res);
}

// Agentic Multi-Turn Chat (LangGraph)
export async function sendChatMessage(message, conversationId = null, documentId = null) {
  const res = await fetch(`${API_BASE}/chat`, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({
      message,
      conversation_id: conversationId || null,
      document_id: documentId || null,
    }),
  });
  return handleResponse(res);
}

export async function getChatHistory(conversationId) {
  const res = await fetch(`${API_BASE}/chat/${encodeURIComponent(conversationId)}/history`);
  return handleResponse(res);
}

export async function deleteChatHistory(conversationId) {
  const res = await fetch(`${API_BASE}/chat/${encodeURIComponent(conversationId)}`, {
    method: 'DELETE',
  });
  return handleResponse(res);
}

// RAG Evaluation
export async function evaluateRAG(payload) {
  const normalized = {
    ...payload,
    query: payload.query || payload.question || '',
    question: payload.question || payload.query || '',
    answer: payload.answer || '',
    contexts: Array.isArray(payload.contexts)
      ? payload.contexts
      : payload.context
      ? (Array.isArray(payload.context) ? payload.context : [payload.context])
      : [],
    ground_truth: payload.ground_truth || payload.groundTruth || null,
  };

  const res = await fetch(`${API_BASE}/evaluation/evaluate`, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify(normalized),
  });
  return handleResponse(res);
}

export async function runBenchmark(testCases = null) {
  const body = testCases ? { test_cases: testCases } : {};
  const res = await fetch(`${API_BASE}/evaluation/benchmark`, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify(body),
  });
  return handleResponse(res);
}

export const api = {
  fetchSystemHealth,
  fetchGeminiStatus,
  fetchDocuments,
  uploadDocument,
  indexDocument,
  fetchDocumentChunks,
  fetchIndexStatus,
  deleteDocumentIndex,
  deleteDocument,
  searchCorpus,
  askRAG,
  sendChatMessage,
  getChatHistory,
  deleteChatHistory,
  evaluateRAG,
  runBenchmark,
};

export default api;
