import React from 'react';
import { Bot, FileText, BarChart3, Activity, ShieldCheck, AlertCircle } from 'lucide-react';

export default function Navbar({ activeTab, setActiveTab, healthStatus, geminiStatus }) {
  const isHealthy = healthStatus && healthStatus.status === 'healthy';
  const isGeminiReady = geminiStatus && geminiStatus.available;

  return (
    <header className="border-b border-white/10 bg-slate-900/80 backdrop-blur sticky top-0 z-50">
      <div className="max-w-7xl mx-auto px-4 h-16 flex items-center justify-between">
        {/* Brand */}
        <div className="flex items-center gap-3">
          <div className="w-10 h-10 rounded-xl bg-gradient-to-tr from-indigo-600 to-violet-500 flex items-center justify-center shadow-lg shadow-indigo-500/20">
            <Bot className="w-6 h-6 text-white" />
          </div>
          <div>
            <h1 className="font-bold text-base md:text-lg leading-tight bg-gradient-to-r from-white via-slate-200 to-slate-400 bg-clip-text text-transparent">
              AI Document Intelligence
            </h1>
            <p className="text-xs text-slate-400">Enterprise Research Assistant & RAG Engine</p>
          </div>
        </div>

        {/* Navigation Tabs */}
        <nav className="flex items-center gap-1 bg-slate-950/60 p-1 rounded-xl border border-white/5">
          <button
            onClick={() => setActiveTab('chat')}
            className={`px-3 py-1.5 rounded-lg text-xs md:text-sm font-medium flex items-center gap-2 transition-all ${
              activeTab === 'chat'
                ? 'bg-indigo-600 text-white shadow-sm shadow-indigo-500/30'
                : 'text-slate-400 hover:text-white hover:bg-white/5'
            }`}
          >
            <Bot className="w-4 h-4" />
            <span>Research Chat</span>
          </button>

          <button
            onClick={() => setActiveTab('documents')}
            className={`px-3 py-1.5 rounded-lg text-xs md:text-sm font-medium flex items-center gap-2 transition-all ${
              activeTab === 'documents'
                ? 'bg-indigo-600 text-white shadow-sm shadow-indigo-500/30'
                : 'text-slate-400 hover:text-white hover:bg-white/5'
            }`}
          >
            <FileText className="w-4 h-4" />
            <span>Documents & Chunks</span>
          </button>

          <button
            onClick={() => setActiveTab('evaluation')}
            className={`px-3 py-1.5 rounded-lg text-xs md:text-sm font-medium flex items-center gap-2 transition-all ${
              activeTab === 'evaluation'
                ? 'bg-indigo-600 text-white shadow-sm shadow-indigo-500/30'
                : 'text-slate-400 hover:text-white hover:bg-white/5'
            }`}
          >
            <BarChart3 className="w-4 h-4" />
            <span>RAG Evaluation</span>
          </button>
        </nav>

        {/* Backend & Model Status Indicator */}
        <div className="hidden lg:flex items-center gap-3">
          <div className="flex items-center gap-1.5 px-2.5 py-1 rounded-full bg-slate-950/80 border border-white/10 text-xs">
            <span
              className={`w-2 h-2 rounded-full ${
                isHealthy ? 'bg-emerald-400 animate-pulse' : 'bg-rose-500'
              }`}
            />
            <span className="text-slate-300">Backend</span>
            <span className={isHealthy ? 'text-emerald-400 font-medium' : 'text-rose-400 font-medium'}>
              {isHealthy ? 'Online' : 'Offline'}
            </span>
          </div>

          <div className="flex items-center gap-1.5 px-2.5 py-1 rounded-full bg-slate-950/80 border border-white/10 text-xs">
            {isGeminiReady ? (
              <ShieldCheck className="w-3.5 h-3.5 text-indigo-400" />
            ) : (
              <AlertCircle className="w-3.5 h-3.5 text-amber-400" />
            )}
            <span className="text-slate-300">Gemini</span>
            <span className={isGeminiReady ? 'text-indigo-400 font-medium' : 'text-amber-400 font-medium'}>
              {isGeminiReady ? 'Connected' : 'Unconfigured'}
            </span>
          </div>
        </div>
      </div>
    </header>
  );
}
