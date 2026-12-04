import React, { useState, useEffect } from 'react';
import Navbar from './components/Navbar';
import DocumentManager from './components/DocumentManager';
import ChunkViewer from './components/ChunkViewer';
import ChatInterface from './components/ChatInterface';
import EvaluationPanel from './components/EvaluationPanel';
import {
  fetchDocuments,
  fetchDocumentChunks,
  fetchSystemHealth,
  fetchGeminiStatus
} from './services/api';
import { AlertTriangle, RefreshCw } from 'lucide-react';

export default function App() {
  const [activeTab, setActiveTab] = useState('chat');
  const [documents, setDocuments] = useState([]);
  const [isLoadingDocs, setIsLoadingDocs] = useState(false);
  const [healthStatus, setHealthStatus] = useState({ status: 'checking', gemini: 'checking' });
  const [inspectedDoc, setInspectedDoc] = useState(null);
  const [inspectedChunks, setInspectedChunks] = useState([]);
  const [isLoadingChunks, setIsLoadingChunks] = useState(false);
  const [globalError, setGlobalError] = useState(null);
  // Track last Research Chat result so EvaluationPanel can load it
  const [lastChatResult, setLastChatResult] = useState(null);

  // Load documents
  const loadDocuments = async (search = '') => {
    setIsLoadingDocs(true);
    try {
      const data = await fetchDocuments(search);
      setDocuments(Array.isArray(data) ? data : (data.documents || []));
      setGlobalError(null);
    } catch (err) {
      console.warn('Could not load documents (backend might still be starting):', err.message);
      // Fallback empty list
      setDocuments([]);
    } finally {
      setIsLoadingDocs(false);
    }
  };

  // Check health and gemini status
  const checkHealth = async () => {
    try {
      const health = await fetchSystemHealth();
      const gemini = await fetchGeminiStatus();
      setHealthStatus({
        status: health.status || 'healthy',
        gemini: gemini.status || 'connected',
        embeddingModel: gemini.embedding_model || 'gemini-embedding-2',
        generationModel: gemini.generation_model || 'gemini-2.5-flash'
      });
    } catch (err) {
      setHealthStatus({ status: 'offline', gemini: 'disconnected' });
    }
  };

  useEffect(() => {
    loadDocuments();
    checkHealth();
    const interval = setInterval(checkHealth, 30000);
    return () => clearInterval(interval);
  }, []);

  // Handle document inspection
  const handleInspectDocument = async (doc) => {
    const docId = doc.id || doc.document_id;
    setInspectedDoc(doc);
    setIsLoadingChunks(true);
    try {
      const chunkData = await fetchDocumentChunks(docId);
      const chunks = Array.isArray(chunkData) ? chunkData : (chunkData.chunks || []);
      setInspectedChunks(chunks);
      setActiveTab('inspect');
    } catch (err) {
      console.error('Failed to load document chunks:', err);
      setInspectedChunks([]);
      setActiveTab('inspect');
    } finally {
      setIsLoadingChunks(false);
    }
  };

  // Inspect by filename or doc_id from citation click
  const handleSelectDocumentForInspection = (docIdentifier) => {
    const found = documents.find(
      d => d.id === docIdentifier || d.document_id === docIdentifier || d.filename === docIdentifier
    );
    if (found) {
      handleInspectDocument(found);
    } else {
      setActiveTab('documents');
    }
  };

  return (
    <div className="min-h-screen flex flex-col bg-slate-950 text-slate-100 selection:bg-indigo-500 selection:text-white">
      {/* Top Header Navbar */}
      <Navbar
        activeTab={activeTab === 'inspect' ? 'documents' : activeTab}
        setActiveTab={setActiveTab}
        healthStatus={healthStatus}
        indexedCount={documents.length}
      />

      {/* Main Content Area */}
      <main className="flex-1 max-w-7xl w-full mx-auto p-4 md:p-6 lg:p-8">
        {healthStatus.status === 'offline' && (
          <div className="mb-6 p-4 rounded-xl bg-amber-950/40 border border-amber-800/80 text-amber-300 text-xs flex items-center justify-between gap-3">
            <div className="flex items-center gap-2.5">
              <AlertTriangle className="w-4 h-4 text-amber-400 shrink-0" />
              <span>
                Backend server is unreachable at{' '}
                <code className="font-mono text-amber-200">
                  {import.meta.env.VITE_API_URL || 'http://127.0.0.1:8000'}
                </code>
                . {import.meta.env.VITE_API_URL
                  ? 'On Render free tier, the backend sleeps after 15 min of inactivity and takes ~30s to wake up — click Retry Connection in a moment.'
                  : 'Ensure the FastAPI application is running.'}
              </span>
            </div>
            <button
              onClick={() => { checkHealth(); loadDocuments(); }}
              className="btn btn-secondary text-xs py-1 px-3 border-amber-700 text-amber-300 hover:bg-amber-900/40 shrink-0"
            >
              Retry Connection
            </button>
          </div>
        )}

        {/* Tab 1: Chat Interface (retained in DOM to preserve chat state across tab switches) */}
        <div className={activeTab === 'chat' ? 'block' : 'hidden'}>
          <ChatInterface
            documents={documents}
            onSelectDocumentForInspection={handleSelectDocumentForInspection}
            onChatResult={setLastChatResult}
          />
        </div>

        {/* Tab 2: Document Manager */}
        <div className={activeTab === 'documents' ? 'block' : 'hidden'}>
          <DocumentManager
            documents={documents}
            onRefresh={loadDocuments}
            onInspectDocument={handleInspectDocument}
          />
        </div>

        {/* Tab 2 Subview: Chunk Viewer Inspector */}
        <div className={activeTab === 'inspect' ? 'block' : 'hidden'}>
          {isLoadingChunks ? (
            <div className="card text-center py-20">
              <RefreshCw className="w-8 h-8 text-indigo-400 animate-spin mx-auto mb-3" />
              <h3 className="text-sm font-medium text-slate-300">Retrieving Document Chunks from Vectorstore...</h3>
            </div>
          ) : (
            <ChunkViewer
              document={inspectedDoc}
              chunks={inspectedChunks}
              onClose={() => setActiveTab('documents')}
            />
          )}
        </div>

        {/* Tab 3: Evaluation Panel */}
        <div className={activeTab === 'evaluation' ? 'block' : 'hidden'}>
          <EvaluationPanel lastChatResult={lastChatResult} documents={documents} />
        </div>
      </main>

      {/* Footer */}
      <footer className="border-t border-slate-900 bg-slate-950/80 py-4 px-6 text-center text-xs text-slate-500">
        <div className="max-w-7xl mx-auto flex flex-col sm:flex-row items-center justify-between gap-2">
          <span>AI Document Intelligence & Research Assistant &copy; 2026</span>
          <div className="flex items-center gap-4 text-[11px]">
            <span>FastAPI Backend</span>
            <span>&bull;</span>
            <span>LangGraph Agentic Workflow</span>
            <span>&bull;</span>
            <span>ChromaDB 768d Vectorstore</span>
            <span>&bull;</span>
            <span>Gemini Embedding 2</span>
          </div>
        </div>
      </footer>
    </div>
  );
}
