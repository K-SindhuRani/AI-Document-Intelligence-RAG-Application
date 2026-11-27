import React, { useState } from 'react';
import {
  ShieldCheck,
  Award,
  Target,
  BarChart3,
  Play,
  CheckCircle2,
  XCircle,
  RefreshCw,
  Sparkles,
  MessageSquare,
  FileSearch,
  ChevronDown,
  AlertTriangle,
  Info,
  Layers,
} from 'lucide-react';
import { evaluateRAG, runBenchmark, fetchDocumentChunks } from '../services/api';

export default function EvaluationPanel({ lastChatResult = null, documents = [] }) {
  // ── All fields start EMPTY ──
  const [question, setQuestion] = useState('');
  const [answer, setAnswer] = useState('');
  const [contextsText, setContextsText] = useState('');
  const [groundTruth, setGroundTruth] = useState('');

  const [isLoading, setIsLoading] = useState(false);
  const [evalResult, setEvalResult] = useState(null);
  const [benchmarkResult, setBenchmarkResult] = useState(null);
  const [isBenchmarking, setIsBenchmarking] = useState(false);
  const [error, setError] = useState(null);

  // Document chunk loader state
  const [selectedDocId, setSelectedDocId] = useState('');
  const [isLoadingChunks, setIsLoadingChunks] = useState(false);
  const [chunkLoadMsg, setChunkLoadMsg] = useState('');

  // ── Load from Research Chat ──
  const handleLoadFromChat = () => {
    if (!lastChatResult) return;
    setQuestion(lastChatResult.question || '');
    setAnswer(lastChatResult.answer || '');
    // Build contexts string from citation snippets / retrieved chunks
    const ctxParts = (lastChatResult.contexts || []).filter(Boolean);
    setContextsText(ctxParts.join('\n\n'));
    setGroundTruth('');
    setEvalResult(null);
    setError(null);
    setChunkLoadMsg('Loaded from Research Chat.');
  };

  // ── Load chunks from ChromaDB for selected document ──
  const handleLoadChunks = async () => {
    if (!selectedDocId) return;
    setIsLoadingChunks(true);
    setChunkLoadMsg('');
    setError(null);
    try {
      const chunks = await fetchDocumentChunks(selectedDocId);
      const chunkArr = Array.isArray(chunks) ? chunks : (chunks.chunks || []);
      if (!chunkArr.length) {
        setChunkLoadMsg('No chunks found — make sure this document is indexed first.');
        return;
      }
      const texts = chunkArr
        .sort((a, b) => (a.page_number ?? 0) - (b.page_number ?? 0) || (a.chunk_index ?? 0) - (b.chunk_index ?? 0))
        .map(c => (c.text || c.content || '').trim())
        .filter(Boolean);
      setContextsText(texts.join('\n\n'));
      setChunkLoadMsg(`Loaded ${texts.length} chunks from ${chunkArr[0]?.filename || 'document'}.`);
      setEvalResult(null);
    } catch (err) {
      setChunkLoadMsg(`Failed to load chunks: ${err.message}`);
    } finally {
      setIsLoadingChunks(false);
    }
  };

  // ── Evaluate ──
  const handleEvaluate = async () => {
    if (!question.trim()) {
      setError('User Question is required. Please provide a question.');
      return;
    }
    if (!answer.trim()) {
      setError('Generated Answer is required. Please provide an answer to evaluate.');
      return;
    }
    if (!contextsText.trim()) {
      setError('Retrieved Document Context is required. Paste context chunks or load them from a document.');
      return;
    }

    setIsLoading(true);
    setError(null);

    const contexts = contextsText
      .split('\n\n')
      .map(c => c.trim())
      .filter(Boolean);

    try {
      const payload = {
        query: question.trim(),
        question: question.trim(),
        answer: answer.trim(),
        contexts: contexts.length > 0 ? contexts : [contextsText.trim()],
        ground_truth: groundTruth.trim() || null,
      };
      const result = await evaluateRAG(payload);
      setEvalResult(result);
    } catch (err) {
      console.error('Evaluation failed:', err);
      setError(err.message || 'Evaluation request failed');
    } finally {
      setIsLoading(false);
    }
  };

  const handleRunBenchmark = async () => {
    setIsBenchmarking(true);
    setError(null);
    try {
      const bench = await runBenchmark();
      setBenchmarkResult(bench);
    } catch (err) {
      setError(err.message || 'Benchmark runner failed');
    } finally {
      setIsBenchmarking(false);
    }
  };

  const handleReset = () => {
    setQuestion('');
    setAnswer('');
    setContextsText('');
    setGroundTruth('');
    setEvalResult(null);
    setError(null);
    setChunkLoadMsg('');
  };

  const getScoreColor = (score) => {
    if (score >= 0.8) return 'text-emerald-400 bg-emerald-950/40 border-emerald-800';
    if (score >= 0.5) return 'text-amber-400 bg-amber-950/40 border-amber-800';
    return 'text-red-400 bg-red-950/40 border-red-800';
  };

  const getProgressColor = (score) => {
    if (score >= 0.8) return 'bg-emerald-500';
    if (score >= 0.5) return 'bg-amber-500';
    return 'bg-red-500';
  };

  const indexedDocs = documents.filter(d => d.is_indexed || d.status === 'indexed');
  const chatAvailable = !!(lastChatResult?.question && lastChatResult?.answer);

  return (
    <div className="space-y-6">
      {/* Top Banner */}
      <div className="p-4 rounded-xl bg-gradient-to-r from-slate-900 via-indigo-950/40 to-slate-900 border border-slate-800 flex flex-col md:flex-row md:items-center justify-between gap-4">
        <div>
          <div className="flex items-center gap-2">
            <span className="badge badge-info">Phase 6 Metric Engine</span>
            <span className="badge badge-success">Automated RAG Triad</span>
          </div>
          <h2 className="text-lg font-semibold text-white mt-1 flex items-center gap-2">
            <ShieldCheck className="w-5 h-5 text-indigo-400" />
            RAG Evaluation &amp; Hallucination Testbench
          </h2>
          <p className="text-xs text-slate-400 mt-0.5">
            Evaluate Faithfulness, Answer Relevancy, and Context Precision. Load real data from Research Chat or select an indexed document.
          </p>
        </div>

        <button
          onClick={handleRunBenchmark}
          disabled={isBenchmarking}
          className="btn btn-primary self-start md:self-auto flex items-center gap-2 text-xs py-2 px-3 shadow-lg shadow-indigo-600/20"
        >
          {isBenchmarking ? <RefreshCw className="w-4 h-4 animate-spin" /> : <BarChart3 className="w-4 h-4" />}
          <span>Run Golden Test Suite</span>
        </button>
      </div>

      {/* Quick Load Actions Row */}
      <div className="flex flex-wrap items-center gap-3">
        {/* Load from Research Chat */}
        <button
          onClick={handleLoadFromChat}
          disabled={!chatAvailable}
          title={chatAvailable ? 'Populate fields from your last Research Chat Q&A' : 'No Research Chat result available yet — ask a question first'}
          className={`flex items-center gap-2 text-xs px-3 py-2 rounded-lg border transition-all ${
            chatAvailable
              ? 'bg-indigo-950/60 border-indigo-700 text-indigo-300 hover:bg-indigo-900/60 hover:border-indigo-500 cursor-pointer'
              : 'bg-slate-900/40 border-slate-800 text-slate-600 cursor-not-allowed'
          }`}
        >
          <MessageSquare className="w-3.5 h-3.5 shrink-0" />
          <span>Load from Research Chat</span>
          {!chatAvailable && (
            <span className="text-[10px] text-slate-600">(no chat yet)</span>
          )}
        </button>

        {/* Document chunk loader */}
        <div className="flex items-center gap-2">
          <div className="flex items-center gap-1.5 bg-slate-950/80 border border-slate-800 rounded-lg px-2.5 py-1.5 text-xs">
            <Layers className="w-3.5 h-3.5 text-slate-400 shrink-0" />
            <select
              value={selectedDocId}
              onChange={e => setSelectedDocId(e.target.value)}
              className="bg-transparent text-slate-200 focus:outline-none cursor-pointer max-w-[200px] truncate"
            >
              <option value="" className="bg-slate-900">Select indexed document…</option>
              {indexedDocs.map(d => (
                <option key={d.id || d.document_id} value={d.id || d.document_id} className="bg-slate-900">
                  {d.filename}
                </option>
              ))}
            </select>
          </div>
          <button
            onClick={handleLoadChunks}
            disabled={!selectedDocId || isLoadingChunks}
            title="Load all indexed chunks from ChromaDB into the context field"
            className={`flex items-center gap-2 text-xs px-3 py-2 rounded-lg border transition-all ${
              selectedDocId && !isLoadingChunks
                ? 'bg-violet-950/60 border-violet-700 text-violet-300 hover:bg-violet-900/60 hover:border-violet-500 cursor-pointer'
                : 'bg-slate-900/40 border-slate-800 text-slate-600 cursor-not-allowed'
            }`}
          >
            {isLoadingChunks
              ? <RefreshCw className="w-3.5 h-3.5 animate-spin shrink-0" />
              : <FileSearch className="w-3.5 h-3.5 shrink-0" />
            }
            <span>Load Chunks</span>
          </button>
        </div>

        {/* Reset */}
        <button
          onClick={handleReset}
          className="flex items-center gap-1.5 text-xs px-2.5 py-2 rounded-lg border border-slate-800 text-slate-500 hover:text-slate-300 hover:border-slate-700 transition-colors"
        >
          <RefreshCw className="w-3.5 h-3.5" />
          Clear All
        </button>
      </div>

      {/* Chunk load status message */}
      {chunkLoadMsg && (
        <div className="flex items-center gap-2 text-xs px-3 py-2 rounded-lg bg-slate-900/80 border border-slate-800 text-slate-300">
          <Info className="w-4 h-4 text-indigo-400 shrink-0" />
          {chunkLoadMsg}
        </div>
      )}

      {/* Main Grid: Inputs vs Results */}
      <div className="grid grid-cols-1 lg:grid-cols-12 gap-5">
        {/* Left Column: Test inputs */}
        <div className="lg:col-span-5 space-y-4">
          <div className="card space-y-3.5">
            <h3 className="text-sm font-semibold text-white flex items-center gap-2">
              <Target className="w-4 h-4 text-indigo-400" />
              Evaluation Inputs
            </h3>

            <div>
              <label className="text-xs text-slate-400 font-medium block mb-1">
                User Question <span className="text-red-400">*</span>
              </label>
              <textarea
                rows={2}
                value={question}
                onChange={e => setQuestion(e.target.value)}
                className="input-field text-xs resize-none"
                placeholder="Paste or type the user question that was asked…"
              />
            </div>

            <div>
              <label className="text-xs text-slate-400 font-medium block mb-1">
                Generated Answer / Response <span className="text-red-400">*</span>
              </label>
              <textarea
                rows={3}
                value={answer}
                onChange={e => setAnswer(e.target.value)}
                className="input-field text-xs resize-none"
                placeholder="Paste or type the AI-generated answer to audit for hallucinations…"
              />
            </div>

            <div>
              <div className="flex justify-between items-center mb-1">
                <label className="text-xs text-slate-400 font-medium">
                  Retrieved Document Context <span className="text-red-400">*</span>
                </label>
                <span className="text-[10px] text-slate-500">Separate chunks with double newline</span>
              </div>
              <textarea
                rows={6}
                value={contextsText}
                onChange={e => setContextsText(e.target.value)}
                className="input-field text-xs font-mono resize-none"
                placeholder={"Paste ChromaDB-retrieved chunks here, or use the loaders above.\n\nSeparate multiple chunks with a blank line."}
              />
              {contextsText.trim() && (
                <p className="text-[10px] text-slate-500 mt-1">
                  {contextsText.split('\n\n').filter(c => c.trim()).length} chunk(s) detected
                </p>
              )}
            </div>

            <div>
              <label className="text-xs text-slate-400 font-medium block mb-1">
                Ground Truth <span className="text-slate-600">(Optional — enables Context Recall &amp; Answer Correctness)</span>
              </label>
              <input
                type="text"
                value={groundTruth}
                onChange={e => setGroundTruth(e.target.value)}
                className="input-field text-xs"
                placeholder="Optional: the ideal expected answer for this question…"
              />
            </div>

            {error && (
              <div className="p-2.5 rounded-lg bg-red-950/40 border border-red-800 text-red-300 text-xs flex items-center gap-2">
                <AlertTriangle className="w-4 h-4 text-red-400 shrink-0" />
                <span>{error}</span>
              </div>
            )}

            <button
              onClick={handleEvaluate}
              disabled={isLoading}
              className="btn btn-primary w-full py-2.5 text-xs flex items-center justify-center gap-2"
            >
              {isLoading ? <RefreshCw className="w-4 h-4 animate-spin" /> : <Play className="w-4 h-4" />}
              <span>{isLoading ? 'Computing RAG Metrics…' : 'Compute Evaluation Metrics'}</span>
            </button>
          </div>

          {/* Usage hints */}
          <div className="p-3 rounded-xl bg-slate-900/60 border border-slate-800 text-xs text-slate-400 space-y-1.5">
            <p className="font-semibold text-slate-300 flex items-center gap-1.5">
              <Sparkles className="w-3.5 h-3.5 text-indigo-400" />
              How to use
            </p>
            <ul className="space-y-1 list-disc pl-4 leading-relaxed">
              <li><strong className="text-slate-300">Chat-based:</strong> Ask a question in Research Chat → switch to Evaluation → click <em>Load from Research Chat</em>.</li>
              <li><strong className="text-slate-300">Document-based:</strong> Select an indexed document → click <em>Load Chunks</em> to populate context from ChromaDB.</li>
              <li><strong className="text-slate-300">Manual:</strong> Type or paste your own Question, Answer, and Context freely.</li>
              <li>Ground Truth is optional — when provided, enables Context Recall and Answer Correctness scores.</li>
            </ul>
          </div>
        </div>

        {/* Right Column: Score Metrics & Claim Breakdown */}
        <div className="lg:col-span-7 space-y-4">
          {evalResult ? (
            <div className="space-y-4">
              {/* Metric Cards Grid */}
              <div className="grid grid-cols-2 sm:grid-cols-3 lg:grid-cols-4 gap-3">
                {/* Overall */}
                <div className={`p-3 rounded-xl border ${getScoreColor(evalResult.overall_score || 0)} flex flex-col justify-between`}>
                  <span className="text-[10px] uppercase font-bold tracking-wider opacity-70">Overall Quality</span>
                  <div className="text-2xl font-bold font-mono my-1">
                    {Number(evalResult.overall_score).toFixed(2)}
                  </div>
                  <div className="w-full bg-slate-800/80 rounded-full h-1.5 overflow-hidden">
                    <div
                      className={`h-full ${getProgressColor(evalResult.overall_score || 0)}`}
                      style={{ width: `${Math.round((evalResult.overall_score || 0) * 100)}%` }}
                    />
                  </div>
                </div>

                {/* Faithfulness */}
                <div className={`p-3 rounded-xl border ${getScoreColor(evalResult.faithfulness?.score || 0)} flex flex-col justify-between`}>
                  <span className="text-[10px] uppercase font-bold tracking-wider opacity-70">Faithfulness</span>
                  <div className="text-2xl font-bold font-mono my-1">
                    {Number(evalResult.faithfulness?.score || 0).toFixed(2)}
                  </div>
                  <div className="w-full bg-slate-800/80 rounded-full h-1.5 overflow-hidden">
                    <div
                      className={`h-full ${getProgressColor(evalResult.faithfulness?.score || 0)}`}
                      style={{ width: `${Math.round((evalResult.faithfulness?.score || 0) * 100)}%` }}
                    />
                  </div>
                </div>

                {/* Relevancy */}
                <div className={`p-3 rounded-xl border ${getScoreColor(evalResult.answer_relevancy?.score || 0)} flex flex-col justify-between`}>
                  <span className="text-[10px] uppercase font-bold tracking-wider opacity-70">Relevancy</span>
                  <div className="text-2xl font-bold font-mono my-1">
                    {Number(evalResult.answer_relevancy?.score || 0).toFixed(2)}
                  </div>
                  <div className="w-full bg-slate-800/80 rounded-full h-1.5 overflow-hidden">
                    <div
                      className={`h-full ${getProgressColor(evalResult.answer_relevancy?.score || 0)}`}
                      style={{ width: `${Math.round((evalResult.answer_relevancy?.score || 0) * 100)}%` }}
                    />
                  </div>
                </div>

                {/* Context Precision */}
                <div className={`p-3 rounded-xl border ${getScoreColor(evalResult.context_precision?.score || 0)} flex flex-col justify-between`}>
                  <span className="text-[10px] uppercase font-bold tracking-wider opacity-70">Precision</span>
                  <div className="text-2xl font-bold font-mono my-1">
                    {Number(evalResult.context_precision?.score || 0).toFixed(2)}
                  </div>
                  <div className="w-full bg-slate-800/80 rounded-full h-1.5 overflow-hidden">
                    <div
                      className={`h-full ${getProgressColor(evalResult.context_precision?.score || 0)}`}
                      style={{ width: `${Math.round((evalResult.context_precision?.score || 0) * 100)}%` }}
                    />
                  </div>
                </div>

                {/* Context Recall (only when ground truth provided) */}
                {evalResult.context_recall && (
                  <div className={`p-3 rounded-xl border ${getScoreColor(evalResult.context_recall.score || 0)} flex flex-col justify-between`}>
                    <span className="text-[10px] uppercase font-bold tracking-wider opacity-70">Context Recall</span>
                    <div className="text-2xl font-bold font-mono my-1">
                      {Number(evalResult.context_recall.score).toFixed(2)}
                    </div>
                    <div className="w-full bg-slate-800/80 rounded-full h-1.5 overflow-hidden">
                      <div
                        className={`h-full ${getProgressColor(evalResult.context_recall.score || 0)}`}
                        style={{ width: `${Math.round((evalResult.context_recall.score || 0) * 100)}%` }}
                      />
                    </div>
                  </div>
                )}

                {/* Answer Correctness (only when ground truth provided) */}
                {evalResult.answer_correctness && (
                  <div className={`p-3 rounded-xl border ${getScoreColor(evalResult.answer_correctness.score || 0)} flex flex-col justify-between`}>
                    <span className="text-[10px] uppercase font-bold tracking-wider opacity-70">Correctness</span>
                    <div className="text-2xl font-bold font-mono my-1">
                      {Number(evalResult.answer_correctness.score).toFixed(2)}
                    </div>
                    <div className="w-full bg-slate-800/80 rounded-full h-1.5 overflow-hidden">
                      <div
                        className={`h-full ${getProgressColor(evalResult.answer_correctness.score || 0)}`}
                        style={{ width: `${Math.round((evalResult.answer_correctness.score || 0) * 100)}%` }}
                      />
                    </div>
                  </div>
                )}
              </div>

              {/* Faithfulness Claims Breakdown */}
              <div className="card space-y-3">
                <div className="flex items-center justify-between pb-2 border-b border-slate-800">
                  <h4 className="text-sm font-semibold text-white flex items-center gap-2">
                    <ShieldCheck className="w-4 h-4 text-emerald-400" />
                    Claim-Level Faithfulness Verification
                  </h4>
                  <span className="badge badge-neutral text-[10px] font-mono">
                    {(evalResult.faithfulness?.claims || evalResult.claims || []).length} atomic claims
                  </span>
                </div>

                {(evalResult.faithfulness?.reasoning || evalResult.faithfulness?.reason) && (
                  <p className="text-xs text-slate-300 italic bg-slate-950/60 p-2.5 rounded-lg border border-slate-800/80">
                    &quot;{evalResult.faithfulness?.reasoning || evalResult.faithfulness?.reason}&quot;
                  </p>
                )}

                <div className="space-y-2 max-h-[360px] overflow-y-auto pr-1">
                  {(evalResult.faithfulness?.claims || evalResult.claims || []).length > 0 ? (
                    (evalResult.faithfulness?.claims || evalResult.claims || []).map((c, i) => {
                      const isSupported = c.is_supported ?? c.supported ?? false;
                      const claimReason = c.reasoning || c.reason || '';
                      return (
                        <div
                          key={i}
                          className={`p-3 rounded-lg border text-xs space-y-1.5 ${
                            isSupported
                              ? 'bg-emerald-950/20 border-emerald-900/50'
                              : 'bg-red-950/25 border-red-900/60'
                          }`}
                        >
                          <div className="flex items-start justify-between gap-2">
                            <div className="flex items-start gap-2">
                              {isSupported ? (
                                <CheckCircle2 className="w-4 h-4 text-emerald-400 shrink-0 mt-0.5" />
                              ) : (
                                <XCircle className="w-4 h-4 text-red-400 shrink-0 mt-0.5" />
                              )}
                              <span className="font-medium text-slate-200">{c.claim}</span>
                            </div>
                            <span
                              className={`badge text-[10px] font-mono shrink-0 ${
                                isSupported ? 'badge-success' : 'badge-error'
                              }`}
                            >
                              {isSupported ? 'SUPPORTED' : 'HALLUCINATION'}
                            </span>
                          </div>

                          {claimReason && (
                            <p className="text-[11px] text-slate-400 pl-6">
                              <strong>Reason:</strong> {claimReason}
                            </p>
                          )}

                          {c.evidence_quote && (
                            <div className="pl-6 text-[11px] text-slate-400">
                              <span className="text-indigo-400 font-mono">Evidence quote:</span>
                              <blockquote className="mt-0.5 pl-2 border-l-2 border-indigo-500/50 text-slate-300 font-mono text-[10px]">
                                &quot;{c.evidence_quote}&quot;
                              </blockquote>
                            </div>
                          )}
                        </div>
                      );
                    })
                  ) : (
                    <div className="text-center py-6 text-slate-500 text-xs">
                      No standalone atomic claims detected or answer acknowledged insufficient context.
                    </div>
                  )}
                </div>
              </div>

              {/* Metric Details Cards */}
              <div className="grid grid-cols-1 sm:grid-cols-2 gap-3">
                <div className="card p-3 space-y-1 text-xs">
                  <span className="font-semibold text-slate-300">Answer Relevancy Details</span>
                  <p className="text-slate-400 text-[11px] leading-relaxed">
                    {evalResult.answer_relevancy?.reasoning || evalResult.answer_relevancy?.reason || 'Evaluated semantic closeness to question intent.'}
                  </p>
                </div>
                <div className="card p-3 space-y-1 text-xs">
                  <span className="font-semibold text-slate-300">Context Precision Details</span>
                  <p className="text-slate-400 text-[11px] leading-relaxed">
                    {evalResult.context_precision?.reasoning || evalResult.context_precision?.reason || 'Evaluated signal-to-noise ratio in retrieved context chunks.'}
                  </p>
                </div>
                {evalResult.context_recall && (
                  <div className="card p-3 space-y-1 text-xs">
                    <span className="font-semibold text-slate-300">Context Recall Details</span>
                    <p className="text-slate-400 text-[11px] leading-relaxed">
                      {evalResult.context_recall?.reasoning || evalResult.context_recall?.reason || 'Evaluated factual coverage against reference answer.'}
                    </p>
                  </div>
                )}
                {evalResult.answer_correctness && (
                  <div className="card p-3 space-y-1 text-xs">
                    <span className="font-semibold text-slate-300">Answer Correctness Details</span>
                    <p className="text-slate-400 text-[11px] leading-relaxed">
                      {evalResult.answer_correctness?.reasoning || evalResult.answer_correctness?.reason || 'Evaluated factual alignment against reference answer.'}
                    </p>
                  </div>
                )}
              </div>
            </div>
          ) : (
            <div className="card text-center py-20 text-slate-500 flex flex-col items-center justify-center">
              <Award className="w-10 h-10 text-slate-600 mb-3" />
              <h3 className="text-base font-medium text-slate-300">RAG Metrics Awaiting Input</h3>
              <p className="text-xs text-slate-500 mt-1 max-w-sm">
                Fill in Question, Answer, and Context — or use the loaders above — then click <strong>Compute Evaluation Metrics</strong>.
              </p>
              <div className="mt-5 flex flex-col gap-2 text-left w-full max-w-xs">
                <div className={`flex items-center gap-2 text-xs px-3 py-2 rounded-lg border ${chatAvailable ? 'border-indigo-800/60 text-indigo-300 bg-indigo-950/30' : 'border-slate-800 text-slate-600'}`}>
                  <MessageSquare className="w-3.5 h-3.5 shrink-0" />
                  {chatAvailable
                    ? 'Research Chat result ready → click "Load from Research Chat"'
                    : 'No Research Chat result yet — ask a question first'}
                </div>
                <div className={`flex items-center gap-2 text-xs px-3 py-2 rounded-lg border ${indexedDocs.length > 0 ? 'border-violet-800/60 text-violet-300 bg-violet-950/30' : 'border-slate-800 text-slate-600'}`}>
                  <FileSearch className="w-3.5 h-3.5 shrink-0" />
                  {indexedDocs.length > 0
                    ? `${indexedDocs.length} indexed document(s) available → select & Load Chunks`
                    : 'No indexed documents yet — upload and index a PDF first'}
                </div>
              </div>
            </div>
          )}

          {/* Golden Benchmark Results */}
          {benchmarkResult && (
            <div className="card border-indigo-900/60 bg-slate-900/90 space-y-3">
              <div className="flex items-center justify-between pb-2 border-b border-slate-800">
                <h4 className="text-sm font-semibold text-white flex items-center gap-2">
                  <BarChart3 className="w-4 h-4 text-indigo-400" />
                  Automated Benchmark Suite Results
                </h4>
                <span className="badge badge-success text-[10px] font-mono">
                  {benchmarkResult.passed_cases}/{benchmarkResult.total_cases} Passed
                </span>
              </div>

              <div className="grid grid-cols-3 gap-2 text-center text-xs">
                <div className="p-2 rounded bg-slate-950/60 border border-slate-800">
                  <span className="text-[10px] text-slate-500 block">Avg Faithfulness</span>
                  <span className="font-mono text-emerald-400 font-bold text-sm">
                    {Number(benchmarkResult.average_faithfulness || 0).toFixed(2)}
                  </span>
                </div>
                <div className="p-2 rounded bg-slate-950/60 border border-slate-800">
                  <span className="text-[10px] text-slate-500 block">Avg Relevancy</span>
                  <span className="font-mono text-indigo-400 font-bold text-sm">
                    {Number(benchmarkResult.average_relevancy || 0).toFixed(2)}
                  </span>
                </div>
                <div className="p-2 rounded bg-slate-950/60 border border-slate-800">
                  <span className="text-[10px] text-slate-500 block">Avg Precision</span>
                  <span className="font-mono text-violet-400 font-bold text-sm">
                    {Number(benchmarkResult.average_precision || 0).toFixed(2)}
                  </span>
                </div>
              </div>

              <div className="space-y-1.5 max-h-48 overflow-y-auto">
                {benchmarkResult.results?.map((res, i) => (
                  <div key={i} className="p-2 rounded bg-slate-950/50 border border-slate-800 flex items-center justify-between text-xs">
                    <span className="text-slate-300 truncate max-w-[280px]">Case #{i + 1}: {res.question}</span>
                    <div className="flex items-center gap-2 font-mono text-[11px]">
                      <span className="text-emerald-400">F: {Number(res.faithfulness?.score || 0).toFixed(2)}</span>
                      <span className="text-indigo-400">R: {Number(res.answer_relevancy?.score || 0).toFixed(2)}</span>
                    </div>
                  </div>
                ))}
              </div>
            </div>
          )}
        </div>
      </div>
    </div>
  );
}
