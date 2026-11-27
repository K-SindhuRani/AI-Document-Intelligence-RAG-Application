import React, { useState } from 'react';
import { Layers, Search, FileText, Hash, Bookmark, Eye, ChevronRight } from 'lucide-react';

export default function ChunkViewer({ document, chunks, onClose }) {
  const [searchTerm, setSearchTerm] = useState('');
  const [selectedPage, setSelectedPage] = useState('all');
  const [activeChunk, setActiveChunk] = useState(chunks && chunks.length > 0 ? chunks[0] : null);

  if (!document) {
    return (
      <div className="card text-center py-12">
        <Layers className="w-12 h-12 text-slate-500 mx-auto mb-3" />
        <h3 className="text-lg font-medium text-slate-300">No Document Selected</h3>
        <p className="text-sm text-slate-500 mt-1">Select an indexed document from the manager to inspect its chunks.</p>
      </div>
    );
  }

  // Derive unique pages
  const pages = Array.from(new Set((chunks || []).map(c => c.page || c.page_number || 1))).sort((a, b) => a - b);

  // Filter chunks
  const filteredChunks = (chunks || []).filter(c => {
    const pageMatch = selectedPage === 'all' || (c.page || c.page_number) === Number(selectedPage);
    const searchMatch = !searchTerm || (c.text || c.content || '').toLowerCase().includes(searchTerm.toLowerCase());
    return pageMatch && searchMatch;
  });

  return (
    <div className="space-y-4">
      {/* Header bar */}
      <div className="flex flex-col md:flex-row md:items-center justify-between gap-3 p-4 rounded-xl bg-slate-900/80 border border-slate-800">
        <div>
          <div className="flex items-center gap-2">
            <span className="badge badge-info">Document Inspection</span>
            <span className="text-xs text-slate-500 font-mono">ID: {document.id || document.document_id}</span>
          </div>
          <h2 className="text-lg font-semibold text-white mt-1 flex items-center gap-2">
            <FileText className="w-5 h-5 text-indigo-400" />
            {document.filename}
          </h2>
          <p className="text-xs text-slate-400 mt-0.5">
            Total chunks: {chunks?.length || 0} | Status: <span className="text-emerald-400 font-medium">{document.status || 'indexed'}</span>
          </p>
        </div>

        {onClose && (
          <button onClick={onClose} className="btn btn-secondary self-start md:self-auto text-xs py-1.5 px-3">
            Back to Document List
          </button>
        )}
      </div>

      {/* Filter and search bar */}
      <div className="flex flex-col sm:flex-row gap-3">
        <div className="relative flex-1">
          <Search className="w-4 h-4 text-slate-500 absolute left-3 top-1/2 -translate-y-1/2" />
          <input
            type="text"
            placeholder="Search chunk text keywords..."
            value={searchTerm}
            onChange={(e) => setSearchTerm(e.target.value)}
            className="input-field pl-9"
          />
        </div>

        <div className="flex items-center gap-2">
          <label className="text-xs text-slate-400 whitespace-nowrap">Filter Page:</label>
          <select
            value={selectedPage}
            onChange={(e) => setSelectedPage(e.target.value)}
            className="input-field py-2 text-xs w-28"
          >
            <option value="all">All Pages</option>
            {pages.map(p => (
              <option key={p} value={p}>Page {p}</option>
            ))}
          </select>
        </div>
      </div>

      {/* Master-detail 2-column view */}
      <div className="grid grid-cols-1 lg:grid-cols-12 gap-4">
        {/* Left: Chunk list */}
        <div className="lg:col-span-5 space-y-2 max-h-[600px] overflow-y-auto pr-1">
          {filteredChunks.length === 0 ? (
            <div className="card text-center py-8 text-slate-500 text-sm">
              No chunks match your filters.
            </div>
          ) : (
            filteredChunks.map((chunk, idx) => {
              const isSelected = activeChunk && (activeChunk.id === chunk.id || activeChunk.chunk_id === chunk.chunk_id || activeChunk.index === chunk.index);
              const chunkPage = chunk.page || chunk.page_number || 1;
              const chunkIdx = chunk.chunk_index ?? chunk.index ?? idx;
              const preview = (chunk.text || chunk.content || '').slice(0, 110);

              return (
                <div
                  key={chunk.id || chunk.chunk_id || idx}
                  onClick={() => setActiveChunk(chunk)}
                  className={`p-3 rounded-lg border text-left cursor-pointer transition-all ${
                    isSelected
                      ? 'bg-indigo-950/40 border-indigo-500 shadow-sm shadow-indigo-950'
                      : 'bg-slate-900/60 border-slate-800 hover:border-slate-700 hover:bg-slate-800/40'
                  }`}
                >
                  <div className="flex items-center justify-between text-xs mb-1.5">
                    <span className="font-mono text-indigo-400 font-medium flex items-center gap-1">
                      <Hash className="w-3 h-3" /> Chunk #{chunkIdx + 1}
                    </span>
                    <span className="badge badge-neutral text-[10px]">
                      Page {chunkPage}
                    </span>
                  </div>
                  <p className="text-xs text-slate-300 line-clamp-2 leading-relaxed">
                    {preview}...
                  </p>
                  <div className="mt-2 flex items-center justify-between text-[11px] text-slate-500">
                    <span>{chunk.text?.length || chunk.content?.length || 0} characters</span>
                    <span className="flex items-center gap-1 text-slate-400 hover:text-indigo-300">
                      View full <ChevronRight className="w-3 h-3" />
                    </span>
                  </div>
                </div>
              );
            })
          )}
        </div>

        {/* Right: Detailed Chunk Inspector */}
        <div className="lg:col-span-7">
          {activeChunk ? (
            <div className="card space-y-4">
              <div className="flex items-center justify-between pb-3 border-b border-slate-800">
                <div className="flex items-center gap-2">
                  <Bookmark className="w-4 h-4 text-indigo-400" />
                  <h3 className="font-medium text-white text-sm">
                    Chunk Details: <span className="font-mono text-indigo-300">#{((activeChunk.chunk_index ?? activeChunk.index) || 0) + 1}</span>
                  </h3>
                </div>
                <div className="flex items-center gap-2">
                  <span className="badge badge-info">Page {activeChunk.page || activeChunk.page_number || 1}</span>
                  {activeChunk.score !== undefined && (
                    <span className="badge badge-success font-mono">
                      Distance: {Number(activeChunk.score).toFixed(4)}
                    </span>
                  )}
                </div>
              </div>

              {/* Chunk text payload */}
              <div>
                <label className="text-xs uppercase tracking-wider text-slate-400 font-semibold mb-1 block">
                  Chunk Text Content
                </label>
                <div className="p-3.5 rounded-lg bg-slate-950/80 border border-slate-800 text-xs text-slate-200 leading-relaxed font-mono whitespace-pre-wrap max-h-72 overflow-y-auto">
                  {activeChunk.text || activeChunk.content || 'Empty chunk content'}
                </div>
              </div>

              {/* Metadata attributes */}
              <div>
                <label className="text-xs uppercase tracking-wider text-slate-400 font-semibold mb-1 block">
                  Vectorstore Metadata
                </label>
                <div className="grid grid-cols-2 gap-2 text-xs">
                  <div className="p-2 rounded bg-slate-950/50 border border-slate-800/80">
                    <span className="text-slate-500 block text-[10px]">Document ID:</span>
                    <span className="font-mono text-slate-300 truncate block">
                      {activeChunk.document_id || document.id || 'N/A'}
                    </span>
                  </div>
                  <div className="p-2 rounded bg-slate-950/50 border border-slate-800/80">
                    <span className="text-slate-500 block text-[10px]">Chunk Index:</span>
                    <span className="font-mono text-slate-300 block">
                      {activeChunk.chunk_index ?? activeChunk.index ?? 0} / {(chunks?.length || 1) - 1}
                    </span>
                  </div>
                  <div className="p-2 rounded bg-slate-950/50 border border-slate-800/80">
                    <span className="text-slate-500 block text-[10px]">Character Count:</span>
                    <span className="font-mono text-slate-300 block">
                      {(activeChunk.text || activeChunk.content || '').length} chars
                    </span>
                  </div>
                  <div className="p-2 rounded bg-slate-950/50 border border-slate-800/80">
                    <span className="text-slate-500 block text-[10px]">Page Number:</span>
                    <span className="font-mono text-indigo-400 block font-medium">
                      Page {activeChunk.page || activeChunk.page_number || 1}
                    </span>
                  </div>
                </div>
              </div>

              {/* Citation tag format helper */}
              <div className="p-2.5 rounded-lg bg-indigo-950/20 border border-indigo-900/50 text-[11px] text-indigo-300 flex items-center justify-between">
                <span>RAG Citation Reference:</span>
                <code className="bg-slate-950 px-2 py-0.5 rounded text-indigo-400 font-mono">
                  [{document.filename}, Page {activeChunk.page || activeChunk.page_number || 1}]
                </code>
              </div>
            </div>
          ) : (
            <div className="card text-center py-16 text-slate-500">
              <Eye className="w-8 h-8 mx-auto mb-2 opacity-50" />
              <p className="text-sm">Click any chunk from the list to inspect full text & metadata</p>
            </div>
          )}
        </div>
      </div>
    </div>
  );
}
