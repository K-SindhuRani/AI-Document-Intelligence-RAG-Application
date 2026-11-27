import React, { useState, useEffect, useRef } from 'react';
import {
  Send,
  Bot,
  User,
  Sparkles,
  RefreshCw,
  Trash2,
  ChevronDown,
  ChevronUp,
  Layers,
  FileText,
  AlertCircle,
  Copy,
  Check,
  Search,
  ExternalLink
} from 'lucide-react';
import { sendChatMessage, getChatHistory, deleteChatHistory } from '../services/api';

export default function ChatInterface({ documents = [], onSelectDocumentForInspection, onChatResult }) {
  const [messages, setMessages] = useState([]);
  const [inputQuestion, setInputQuestion] = useState('');
  const [conversationId, setConversationId] = useState(() => {
    try {
      return localStorage.getItem('ai_doc_active_conversation_id') || ('conv_' + Math.random().toString(36).substring(2, 9));
    } catch {
      return 'conv_' + Math.random().toString(36).substring(2, 9);
    }
  });
  const [selectedDocId, setSelectedDocId] = useState('');
  const [isLoading, setIsLoading] = useState(false);
  const [error, setError] = useState(null);
  const [copiedIndex, setCopiedIndex] = useState(null);
  const [expandedTrace, setExpandedTrace] = useState({});

  const messagesEndRef = useRef(null);
  const textareaRef = useRef(null);

  // Sync conversation ID with localStorage
  useEffect(() => {
    if (conversationId) {
      try {
        localStorage.setItem('ai_doc_active_conversation_id', conversationId);
      } catch (e) {
        console.warn('Failed to persist conversation ID:', e);
      }
    }
  }, [conversationId]);

  // Auto-scroll on new message
  useEffect(() => {
    messagesEndRef.current?.scrollIntoView({ behavior: 'smooth' });
  }, [messages, isLoading]);

  // Load history when conversationId changes
  useEffect(() => {
    async function loadHistory() {
      if (!conversationId) return;
      try {
        const hist = await getChatHistory(conversationId);
        if (hist && hist.messages && hist.messages.length > 0) {
          // Format saved history to UI messages
          const formatted = hist.messages.map((m, idx) => ({
            id: m.id || idx,
            role: (m.role === 'human' || m.role === 'user') ? 'user' : 'assistant',
            content: m.content,
            citations: m.citations || [],
            trace: null
          }));
          setMessages(formatted);
        } else {
          setMessages([]);
        }
      } catch (err) {
        // Conversation doesn't exist yet, start fresh
        setMessages([]);
      }
    }
    loadHistory();
  }, [conversationId]);

  const handleStartNewChat = () => {
    const newId = 'conv_' + Math.random().toString(36).substring(2, 9);
    try {
      localStorage.setItem('ai_doc_active_conversation_id', newId);
    } catch (e) {
      console.warn('Failed to save to localStorage:', e);
    }
    setConversationId(newId);
    setMessages([]);
    setError(null);
  };

  const handleClearChat = async () => {
    if (!window.confirm('Are you sure you want to clear this conversation history?')) return;
    try {
      await deleteChatHistory(conversationId);
      const newId = 'conv_' + Math.random().toString(36).substring(2, 9);
      try {
        localStorage.setItem('ai_doc_active_conversation_id', newId);
      } catch (e) {
        console.warn('Failed to save to localStorage:', e);
      }
      setConversationId(newId);
      setMessages([]);
      setError(null);
    } catch (err) {
      console.error('Failed to delete chat:', err);
    }
  };

  const handleSendMessage = async (customPrompt) => {
    const textToSend = customPrompt || inputQuestion;
    if (!textToSend.trim() || isLoading) return;

    const userMessage = {
      id: Date.now(),
      role: 'user',
      content: textToSend.trim(),
    };

    setMessages(prev => [...prev, userMessage]);
    setInputQuestion('');
    setIsLoading(true);
    setError(null);

    try {
      const response = await sendChatMessage(
        textToSend.trim(),
        conversationId,
        selectedDocId ? selectedDocId : null
      );

      const citationSnippets = (response.source_citations || response.citations || [])
        .map(c => c.snippet || c.text || '')
        .filter(Boolean);

      const assistantMessage = {
        id: Date.now() + 1,
        role: 'assistant',
        content: response.answer || response.response || 'No answer generated.',
        citations: response.source_citations || response.citations || [],
        trace: {
          decomposedQueries: response.decomposed_queries || [],
          relevanceStatus: response.relevance_status || 'sufficient',
          retrievedCount: response.retrieved_chunks_count || response.retrieved_chunks?.length || 0,
          documentFilter: response.document_id || null,
        }
      };

      setMessages(prev => [...prev, assistantMessage]);

      // Notify parent (App) so EvaluationPanel can load from Research Chat
      if (typeof onChatResult === 'function') {
        onChatResult({
          question: textToSend.trim(),
          answer: response.answer || response.response || '',
          contexts: citationSnippets,
        });
      }
    } catch (err) {
      console.error('Chat error:', err);
      setError(err.message || 'Failed to communicate with research assistant.');
    } finally {
      setIsLoading(false);
    }
  };

  const handleKeyDown = (e) => {
    if (e.key === 'Enter' && !e.shiftKey) {
      e.preventDefault();
      handleSendMessage();
    }
  };

  const handleCopy = (text, idx) => {
    navigator.clipboard.writeText(text);
    setCopiedIndex(idx);
    setTimeout(() => setCopiedIndex(null), 2000);
  };

  const toggleTrace = (idx) => {
    setExpandedTrace(prev => ({ ...prev, [idx]: !prev[idx] }));
  };

  const samplePrompts = [
    "Summarize the main methodology and key contributions.",
    "What are the primary conclusions and future research directions?",
    "Extract any performance benchmarks, datasets, and numerical metrics.",
    "Does the text discuss security, ethical, or architectural limitations?"
  ];

  return (
    <div className="flex flex-col h-[calc(100vh-140px)] max-h-[880px] bg-slate-900/60 border border-slate-800 rounded-2xl overflow-hidden shadow-2xl">
      {/* Top Bar / Header */}
      <div className="p-3.5 bg-slate-900 border-b border-slate-800 flex flex-wrap items-center justify-between gap-3">
        <div className="flex items-center gap-3">
          <div className="w-9 h-9 rounded-xl bg-gradient-to-tr from-indigo-600 to-violet-500 flex items-center justify-center text-white shadow-md shadow-indigo-600/30">
            <Bot className="w-5 h-5" />
          </div>
          <div>
            <div className="flex items-center gap-2">
              <h2 className="text-sm font-semibold text-white">LangGraph Research Agent</h2>
              <span className="badge badge-success text-[10px] py-0.5">Active</span>
            </div>
            <p className="text-xs text-slate-400 font-mono">
              Thread: <span className="text-indigo-400">{conversationId}</span>
            </p>
          </div>
        </div>

        {/* Controls: Scope filter & actions */}
        <div className="flex items-center gap-2">
          {/* Document Scope Filter */}
          <div className="flex items-center gap-1.5 bg-slate-950/80 border border-slate-800 rounded-lg px-2.5 py-1 text-xs">
            <Layers className="w-3.5 h-3.5 text-slate-400" />
            <select
              value={selectedDocId}
              onChange={(e) => setSelectedDocId(e.target.value)}
              className="bg-transparent text-slate-200 focus:outline-none cursor-pointer max-w-[160px] truncate"
            >
              <option value="" className="bg-slate-900">All Indexed Documents</option>
              {documents.map((d) => (
                <option key={d.id || d.document_id} value={d.id || d.document_id} className="bg-slate-900">
                  {d.filename}
                </option>
              ))}
            </select>
          </div>

          <button
            onClick={handleStartNewChat}
            className="btn btn-secondary text-xs py-1.5 px-2.5 flex items-center gap-1.5"
            title="Start fresh conversation"
          >
            <Sparkles className="w-3.5 h-3.5 text-indigo-400" />
            <span>New Chat</span>
          </button>

          <button
            onClick={handleClearChat}
            disabled={messages.length === 0}
            className="btn btn-ghost text-xs py-1.5 px-2 text-slate-400 hover:text-red-400"
            title="Clear current thread"
          >
            <Trash2 className="w-3.5 h-3.5" />
          </button>
        </div>
      </div>

      {/* Message Stream */}
      <div className="flex-1 overflow-y-auto p-4 md:p-6 space-y-5">
        {messages.length === 0 ? (
          <div className="h-full flex flex-col items-center justify-center text-center max-w-lg mx-auto py-8">
            <div className="w-14 h-14 rounded-2xl bg-indigo-950/60 border border-indigo-800/50 flex items-center justify-center text-indigo-400 mb-4 shadow-lg shadow-indigo-950">
              <Bot className="w-7 h-7" />
            </div>
            <h3 className="text-base font-semibold text-white">Document Research Assistant</h3>
            <p className="text-xs text-slate-400 mt-1.5 leading-relaxed">
              Ask deep questions across your indexed research PDFs. Powered by LangGraph agentic reasoning, multi-query decomposition, and ChromaDB vector retrieval with strict citation grounding.
            </p>

            <div className="w-full mt-6 space-y-2">
              <span className="text-[11px] font-medium uppercase tracking-wider text-slate-500 block">Suggested Inquiries</span>
              <div className="grid grid-cols-1 sm:grid-cols-2 gap-2 text-left">
                {samplePrompts.map((prompt, i) => (
                  <button
                    key={i}
                    onClick={() => handleSendMessage(prompt)}
                    className="p-2.5 rounded-lg bg-slate-900/80 hover:bg-slate-800/90 border border-slate-800 hover:border-indigo-600/50 text-xs text-slate-300 transition-all text-left group"
                  >
                    <span className="text-indigo-400 group-hover:text-indigo-300 font-mono text-[10px] mr-1.5">0{i+1}.</span>
                    {prompt}
                  </button>
                ))}
              </div>
            </div>
          </div>
        ) : (
          messages.map((msg, idx) => (
            <div
              key={msg.id || idx}
              className={`flex gap-3 ${msg.role === 'user' ? 'justify-end' : 'justify-start'}`}
            >
              {msg.role === 'assistant' && (
                <div className="w-8 h-8 rounded-lg bg-indigo-600/20 border border-indigo-500/30 flex items-center justify-center text-indigo-400 shrink-0 mt-1">
                  <Bot className="w-4 h-4" />
                </div>
              )}

              <div className={`max-w-[85%] md:max-w-[75%] space-y-2 ${msg.role === 'user' ? 'items-end' : 'items-start'}`}>
                {/* Message Bubble */}
                <div
                  className={`p-4 rounded-2xl text-xs md:text-sm leading-relaxed ${
                    msg.role === 'user'
                      ? 'bg-indigo-600 text-white rounded-tr-none shadow-md shadow-indigo-600/20'
                      : 'bg-slate-800/80 text-slate-100 rounded-tl-none border border-slate-700/60 shadow-md shadow-slate-950/40'
                  }`}
                >
                  <div className="whitespace-pre-wrap">{msg.content}</div>

                  {/* Assistant Actions Bar */}
                  {msg.role === 'assistant' && (
                    <div className="mt-3 pt-2.5 border-t border-slate-700/50 flex items-center justify-between text-xs text-slate-400">
                      <div className="flex items-center gap-2">
                        {msg.trace && (
                          <button
                            onClick={() => toggleTrace(idx)}
                            className="flex items-center gap-1 text-[11px] text-indigo-400 hover:text-indigo-300 transition-colors"
                          >
                            <span>Agent Trace</span>
                            {expandedTrace[idx] ? <ChevronUp className="w-3 h-3" /> : <ChevronDown className="w-3 h-3" />}
                          </button>
                        )}
                      </div>

                      <button
                        onClick={() => handleCopy(msg.content, idx)}
                        className="p-1 hover:text-white transition-colors rounded"
                        title="Copy answer"
                      >
                        {copiedIndex === idx ? <Check className="w-3.5 h-3.5 text-emerald-400" /> : <Copy className="w-3.5 h-3.5" />}
                      </button>
                    </div>
                  )}
                </div>

                {/* Grounded Citation Chips */}
                {msg.citations && msg.citations.length > 0 && (
                  <div className="p-2.5 rounded-xl bg-slate-900/90 border border-slate-800/80 space-y-1.5">
                    <span className="text-[10px] uppercase font-bold tracking-wider text-slate-400 flex items-center gap-1">
                      <FileText className="w-3 h-3 text-indigo-400" />
                      Verified Document Citations ({msg.citations.length})
                    </span>
                    <div className="flex flex-wrap gap-1.5">
                      {msg.citations.map((c, cIdx) => (
                        <span
                          key={cIdx}
                          className="citation-chip cursor-pointer hover:border-indigo-500 hover:text-indigo-200 transition-all flex items-center gap-1"
                          onClick={() => {
                            if (onSelectDocumentForInspection) {
                              onSelectDocumentForInspection(c.document_id || c.filename);
                            }
                          }}
                          title={`Page ${c.page || c.page_number} - Click to inspect source`}
                        >
                          <span className="text-indigo-400 font-semibold">{c.filename || 'Document'}</span>
                          <span className="text-slate-400">P.{c.page || c.page_number || 1}</span>
                          <ExternalLink className="w-2.5 h-2.5 text-slate-500" />
                        </span>
                      ))}
                    </div>
                  </div>
                )}

                {/* Agent Reasoning Trace Drawer */}
                {msg.trace && expandedTrace[idx] && (
                  <div className="p-3 rounded-xl bg-slate-950/80 border border-indigo-900/40 text-xs space-y-2">
                    <div className="flex items-center justify-between text-[11px] pb-1.5 border-b border-slate-800">
                      <span className="font-semibold text-indigo-300 flex items-center gap-1">
                        <Sparkles className="w-3 h-3 text-indigo-400" /> LangGraph Execution Trace
                      </span>
                      <span className="badge badge-info text-[10px]">
                        {msg.trace.retrievedCount} chunks evaluated
                      </span>
                    </div>

                    {msg.trace.decomposedQueries && msg.trace.decomposedQueries.length > 0 && (
                      <div>
                        <span className="text-[10px] text-slate-500 uppercase font-mono block mb-1">
                          Decomposed Sub-Queries:
                        </span>
                        <ul className="space-y-1 pl-1">
                          {msg.trace.decomposedQueries.map((dq, qIdx) => (
                            <li key={qIdx} className="text-slate-300 text-[11px] flex items-start gap-1.5">
                              <Search className="w-3 h-3 text-indigo-400 shrink-0 mt-0.5" />
                              <span>{dq}</span>
                            </li>
                          ))}
                        </ul>
                      </div>
                    )}

                    <div className="flex items-center gap-2 pt-1 text-[11px] text-slate-400">
                      <span>Relevance:</span>
                      <span className="badge badge-success text-[10px] font-mono">
                        {msg.trace.relevanceStatus}
                      </span>
                    </div>
                  </div>
                )}
              </div>

              {msg.role === 'user' && (
                <div className="w-8 h-8 rounded-lg bg-indigo-600 flex items-center justify-center text-white shrink-0 mt-1 shadow-sm">
                  <User className="w-4 h-4" />
                </div>
              )}
            </div>
          ))
        )}

        {/* Loading Bubble */}
        {isLoading && (
          <div className="flex gap-3 justify-start">
            <div className="w-8 h-8 rounded-lg bg-indigo-600/20 border border-indigo-500/30 flex items-center justify-center text-indigo-400 shrink-0 mt-1 animate-pulse">
              <Bot className="w-4 h-4" />
            </div>
            <div className="bg-slate-800/80 rounded-2xl rounded-tl-none p-4 border border-slate-700/60 flex items-center gap-3">
              <RefreshCw className="w-4 h-4 text-indigo-400 animate-spin" />
              <div className="text-xs text-slate-300 space-y-0.5">
                <p className="font-medium text-white">Analyzing & retrieving context...</p>
                <p className="text-[11px] text-slate-400">Decomposing query, querying ChromaDB vectorstore, and validating citations.</p>
              </div>
            </div>
          </div>
        )}

        {/* Error notification */}
        {error && (
          <div className="p-3.5 rounded-xl bg-red-950/40 border border-red-800/60 text-red-300 text-xs flex items-start gap-2.5">
            <AlertCircle className="w-4 h-4 shrink-0 text-red-400 mt-0.5" />
            <div className="flex-1">
              <p className="font-semibold text-red-200">Execution Error</p>
              <p className="mt-0.5 text-slate-300">{error}</p>
            </div>
            <button
              onClick={() => handleSendMessage()}
              className="btn btn-secondary text-[11px] py-1 px-2.5 border-red-700 text-red-300 hover:bg-red-900/30"
            >
              Retry
            </button>
          </div>
        )}

        <div ref={messagesEndRef} />
      </div>

      {/* Input Control Area */}
      <div className="p-3 bg-slate-900 border-t border-slate-800">
        <div className="relative flex items-end gap-2 bg-slate-950/90 border border-slate-700 rounded-xl p-2 focus-within:border-indigo-500 focus-within:ring-1 focus-within:ring-indigo-500/30 transition-all">
          <textarea
            ref={textareaRef}
            rows={2}
            value={inputQuestion}
            onChange={(e) => setInputQuestion(e.target.value)}
            onKeyDown={handleKeyDown}
            placeholder="Ask a question about your indexed documents (Enter to send, Shift+Enter for new line)..."
            className="w-full bg-transparent text-slate-100 placeholder-slate-500 text-xs md:text-sm resize-none focus:outline-none px-2 py-1"
            disabled={isLoading}
          />
          <button
            onClick={() => handleSendMessage()}
            disabled={!inputQuestion.trim() || isLoading}
            className={`btn btn-primary p-2.5 rounded-lg shrink-0 ${
              !inputQuestion.trim() || isLoading ? 'opacity-40 cursor-not-allowed' : ''
            }`}
            title="Send inquiry"
          >
            {isLoading ? <RefreshCw className="w-4 h-4 animate-spin" /> : <Send className="w-4 h-4" />}
          </button>
        </div>
        <div className="mt-1.5 flex items-center justify-between text-[11px] text-slate-500 px-1">
          <span>Targeting: <strong className="text-slate-400 font-mono">{selectedDocId ? 'Single Document' : 'Cross-Document Corpus'}</strong></span>
          <span>Powered by Gemini 2.5 Flash + ChromaDB</span>
        </div>
      </div>
    </div>
  );
}
