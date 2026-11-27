import React, { useState, useMemo, useEffect } from 'react';
import {
  UploadCloud,
  CheckCircle2,
  Clock,
  Trash2,
  Database,
  AlertTriangle,
  AlertCircle,
  FileCode,
  Search,
  Eye,
  RefreshCw,
  X,
  Calendar,
  Layers,
  FileText
} from 'lucide-react';
import { api } from '../services/api';

/**
 * Format bytes into human-readable string (KB or MB).
 * Safely handles 0, null, undefined, or NaN without displaying "NaN MB".
 */
export function formatFileSize(bytes) {
  if (bytes === undefined || bytes === null || isNaN(bytes) || bytes <= 0) {
    return '0 KB';
  }
  const kb = bytes / 1024;
  if (kb < 1024) {
    return `${Math.round(kb)} KB`;
  }
  const mb = kb / 1024;
  return `${mb.toFixed(2)} MB`;
}

/**
 * Format timestamp into locale-aware human readable string.
 */
export function formatUploadDate(doc) {
  const ts = doc.uploaded_at || doc.created_at;
  if (!ts) return 'Recently';
  try {
    const d = typeof ts === 'number' ? new Date(ts > 1e11 ? ts : ts * 1000) : new Date(ts);
    if (isNaN(d.getTime())) return 'Recently';
    return d.toLocaleString(undefined, {
      month: 'short',
      day: 'numeric',
      year: 'numeric',
      hour: '2-digit',
      minute: '2-digit',
    });
  } catch {
    return 'Recently';
  }
}

/**
 * Priority ordering weight for document categorization:
 * 1. Successfully indexed documents (0)
 * 2. Recently uploaded but not yet indexed documents (1)
 * 3. Documents with indexing failures (2)
 * 4. Documents that require OCR or additional processing (3)
 */
export function getStatusPriority(doc) {
  const status = (doc.indexing_status || doc.status || '').toLowerCase();
  if (doc.is_indexed || status === 'indexed') return 0;
  if (status === 'indexing_failed' || status === 'failed') return 2;
  if (status === 'ocr_required') return 3;
  return 1; // ready to index / uploaded / processing
}

/**
 * Convert timestamp to numeric milliseconds for comparison.
 */
export function getTimestampMs(doc) {
  const ts = doc.uploaded_at || doc.created_at;
  if (!ts) return 0;
  if (typeof ts === 'number') {
    return ts > 1e11 ? ts : ts * 1000;
  }
  const parsed = new Date(ts).getTime();
  return isNaN(parsed) ? 0 : parsed;
}

export default function DocumentManager({
  documents = [],
  onRefresh,
  onInspectDocument,
}) {
  const [uploading, setUploading] = useState(false);
  const [indexingId, setIndexingId] = useState(null);
  const [errorMessage, setErrorMessage] = useState('');
  const [successMessage, setSuccessMessage] = useState('');
  const [selectedDocId, setSelectedDocId] = useState(null);
  const [recentUpload, setRecentUpload] = useState(null);

  // Search state
  const [searchInput, setSearchInput] = useState('');
  const [activeSearchQuery, setActiveSearchQuery] = useState('');
  const [isSearching, setIsSearching] = useState(false);

  // Debounced search trigger for large document repositories
  useEffect(() => {
    const timer = setTimeout(() => {
      setActiveSearchQuery(searchInput.trim());
    }, 300);
    return () => clearTimeout(timer);
  }, [searchInput]);

  const handleSearchSubmit = async (e) => {
    if (e) e.preventDefault();
    const query = searchInput.trim();
    setActiveSearchQuery(query);
    if (onRefresh) {
      setIsSearching(true);
      try {
        await onRefresh(query);
      } finally {
        setIsSearching(false);
      }
    }
  };

  const handleClearSearch = async () => {
    setSearchInput('');
    setActiveSearchQuery('');
    if (onRefresh) {
      setIsSearching(true);
      try {
        await onRefresh('');
      } finally {
        setIsSearching(false);
      }
    }
  };

  const handleFileUpload = async (event) => {
    const file = event.target.files && event.target.files[0];
    if (!file) return;

    if (!file.name.toLowerCase().endsWith('.pdf')) {
      setErrorMessage('Please select a valid PDF file (.pdf)');
      return;
    }

    if (file.size > 10 * 1024 * 1024) {
      setErrorMessage('File size exceeds the 10 MB limit.');
      return;
    }

    setUploading(true);
    setErrorMessage('');
    setSuccessMessage('');

    try {
      const res = await api.uploadDocument(file);
      setSelectedDocId(res.document_id);
      setRecentUpload({
        document_id: res.document_id,
        filename: res.filename,
        chunk_previews: res.chunk_previews || [],
      });

      setSuccessMessage(
        `Successfully uploaded '${res.filename}' (${res.total_pages} page(s), ${res.total_chunks} chunks). Ready for indexing.`
      );

      // Refresh documents list from backend immediately
      if (onRefresh) {
        await onRefresh(activeSearchQuery);
      }
    } catch (err) {
      setErrorMessage(err.message || 'Failed to upload document.');
    } finally {
      setUploading(false);
      event.target.value = '';
    }
  };

  const handleIndexDocument = async (docId) => {
    setIndexingId(docId);
    setErrorMessage('');
    setSuccessMessage('');

    try {
      const res = await api.indexDocument(docId);
      setSuccessMessage(`Document successfully indexed into ChromaDB (${res.indexed_chunks} vectors generated).`);
      if (onRefresh) {
        await onRefresh(activeSearchQuery);
      }
    } catch (err) {
      setErrorMessage(err.message || 'Failed to index document.');
    } finally {
      setIndexingId(null);
    }
  };

  const handleDeleteIndex = async (docId) => {
    if (!window.confirm('Are you sure you want to delete this document from the vector store?')) return;
    try {
      await api.deleteDocumentIndex(docId);
      setSuccessMessage('Document vectors successfully deleted from ChromaDB.');
      if (onRefresh) {
        await onRefresh(activeSearchQuery);
      }
    } catch (err) {
      setErrorMessage(err.message || 'Failed to delete vectors.');
    }
  };

  // Filter and sort documents:
  // 1. Partial, case-insensitive filename matching
  // 2. Priority: Indexed -> Ready to Index -> Indexing Failed -> OCR Required
  // 3. Within each group, sort by upload date descending
  const filteredAndSortedDocs = useMemo(() => {
    const list = Array.isArray(documents) ? [...documents] : [];
    const query = activeSearchQuery.toLowerCase();

    const filtered = query
      ? list.filter((doc) => (doc.filename || '').toLowerCase().includes(query))
      : list;

    return filtered.sort((a, b) => {
      const priorityA = getStatusPriority(a);
      const priorityB = getStatusPriority(b);
      if (priorityA !== priorityB) {
        return priorityA - priorityB;
      }
      return getTimestampMs(b) - getTimestampMs(a);
    });
  }, [documents, activeSearchQuery]);

  const activeDoc = filteredAndSortedDocs.find(
    (d) => (d.document_id || d.id) === selectedDocId
  ) || (recentUpload && recentUpload.document_id === selectedDocId ? recentUpload : null);

  const previewsToShow =
    (activeDoc && activeDoc.chunk_previews && activeDoc.chunk_previews.length > 0)
      ? activeDoc.chunk_previews
      : (recentUpload && recentUpload.chunk_previews ? recentUpload.chunk_previews : []);

  // Helper to render accurate status badges
  const renderStatusBadge = (doc) => {
    const docId = doc.document_id || doc.id;
    if (indexingId === docId) {
      return (
        <span className="inline-flex items-center gap-1.5 px-2.5 py-1 rounded-full text-xs font-medium bg-indigo-500/20 text-indigo-300 border border-indigo-500/40">
          <span className="w-3 h-3 border-2 border-indigo-400 border-t-transparent rounded-full animate-spin" />
          <span>Indexing</span>
        </span>
      );
    }

    const status = (doc.indexing_status || doc.status || '').toLowerCase();
    const isIndexed = doc.is_indexed || status === 'indexed';

    if (isIndexed) {
      return (
        <span className="inline-flex items-center gap-1.5 px-2.5 py-1 rounded-full text-xs font-medium bg-emerald-500/20 text-emerald-300 border border-emerald-500/40">
          <CheckCircle2 className="w-3.5 h-3.5 text-emerald-400" />
          <span>Indexed</span>
        </span>
      );
    }

    if (status === 'indexing_failed' || status === 'failed') {
      return (
        <span className="inline-flex items-center gap-1.5 px-2.5 py-1 rounded-full text-xs font-medium bg-rose-500/20 text-rose-300 border border-rose-500/40">
          <AlertTriangle className="w-3.5 h-3.5 text-rose-400" />
          <span>Indexing Failed</span>
        </span>
      );
    }

    if (status === 'ocr_required') {
      return (
        <span className="inline-flex items-center gap-1.5 px-2.5 py-1 rounded-full text-xs font-medium bg-orange-500/20 text-orange-300 border border-orange-500/40">
          <AlertCircle className="w-3.5 h-3.5 text-orange-400" />
          <span>OCR Required</span>
        </span>
      );
    }

    return (
      <span className="inline-flex items-center gap-1.5 px-2.5 py-1 rounded-full text-xs font-medium bg-amber-500/20 text-amber-300 border border-amber-500/40">
        <Clock className="w-3.5 h-3.5 text-amber-400" />
        <span>Ready to Index</span>
      </span>
    );
  };

  return (
    <div className="space-y-6">
      {/* Upload Dropzone */}
      <div className="glass-panel p-6 border-dashed border-2 border-indigo-500/30 hover:border-indigo-500/60 transition-all text-center">
        <label className="cursor-pointer block">
          <UploadCloud className="w-12 h-12 mx-auto text-indigo-400 mb-2 animate-bounce" />
          <h3 className="font-semibold text-lg text-white">Upload PDF Document</h3>
          <p className="text-sm text-slate-400 mt-1">
            Drag and drop or click to select a research paper, resume, financial audit, or technical manual.
          </p>
          <p className="text-xs text-slate-500 mt-1">Maximum file size: 10 MB • Standard and multi-page PDFs</p>
          <input
            type="file"
            accept=".pdf,application/pdf"
            onChange={handleFileUpload}
            disabled={uploading}
            className="hidden"
          />
        </label>
        {uploading && (
          <div className="mt-4 flex items-center justify-center gap-2 text-indigo-400 text-sm">
            <span className="w-4 h-4 border-2 border-indigo-400 border-t-transparent rounded-full animate-spin" />
            <span>Parsing pages and generating semantic text chunks...</span>
          </div>
        )}
      </div>

      {/* Status Notifications */}
      {errorMessage && (
        <div className="p-3 bg-rose-500/10 border border-rose-500/30 rounded-lg flex items-center gap-2 text-rose-300 text-sm">
          <AlertTriangle className="w-4 h-4 flex-shrink-0" />
          <span>{errorMessage}</span>
        </div>
      )}
      {successMessage && (
        <div className="p-3 bg-emerald-500/10 border border-emerald-500/30 rounded-lg flex items-center gap-2 text-emerald-300 text-sm">
          <CheckCircle2 className="w-4 h-4 flex-shrink-0" />
          <span>{successMessage}</span>
        </div>
      )}

      {/* Document Library Section */}
      <div className="glass-panel p-5">
        {/* Header & Controls */}
        <div className="flex flex-col md:flex-row md:items-center justify-between gap-4 mb-4">
          <div>
            <h2 className="font-bold text-base text-white flex items-center gap-2">
              <Database className="w-4 h-4 text-indigo-400" />
              <span>Ingested Documents Repository</span>
              <span className="text-xs text-slate-400 bg-white/10 px-2 py-0.5 rounded-full font-mono">
                {filteredAndSortedDocs.length} {filteredAndSortedDocs.length === 1 ? 'doc' : 'docs'}
                {activeSearchQuery && ` of ${documents.length}`}
              </span>
            </h2>
            <p className="text-xs text-slate-400 mt-0.5">
              Prioritized by Indexed status, then sorted by most recent upload date
            </p>
          </div>

          <div className="flex items-center gap-2">
            {/* Search Input Form */}
            <form onSubmit={handleSearchSubmit} className="relative flex items-center">
              <div className="relative">
                <Search className="w-4 h-4 text-slate-400 absolute left-3 top-1/2 -translate-y-1/2 pointer-events-none" />
                <input
                  type="text"
                  placeholder="Search by filename..."
                  value={searchInput}
                  onChange={(e) => setSearchInput(e.target.value)}
                  className="bg-slate-900/80 border border-white/15 focus:border-indigo-500 rounded-lg pl-9 pr-8 py-1.5 text-xs text-white placeholder-slate-500 focus:outline-none focus:ring-1 focus:ring-indigo-500 w-56 md:w-64 transition-all"
                />
                {searchInput && (
                  <button
                    type="button"
                    onClick={handleClearSearch}
                    className="absolute right-2.5 top-1/2 -translate-y-1/2 text-slate-400 hover:text-white"
                    title="Clear search"
                  >
                    <X className="w-3.5 h-3.5" />
                  </button>
                )}
              </div>

              <button
                type="submit"
                className="btn btn-primary text-xs py-1.5 px-3 ml-2 flex items-center gap-1"
                title="Search documents"
              >
                <span>Search</span>
              </button>
            </form>

            {onRefresh && (
              <button
                onClick={() => onRefresh(activeSearchQuery)}
                disabled={isSearching}
                className="btn btn-secondary text-xs py-1.5 px-2.5 flex items-center gap-1.5"
                title="Refresh document repository"
              >
                <RefreshCw className={`w-3.5 h-3.5 ${isSearching ? 'animate-spin' : ''}`} />
                <span className="hidden sm:inline">Refresh</span>
              </button>
            )}
          </div>
        </div>

        {/* Empty States */}
        {documents.length === 0 ? (
          <div className="text-center py-12 text-slate-500 text-sm">
            <UploadCloud className="w-10 h-10 mx-auto text-slate-600 mb-2" />
            <p className="font-medium text-slate-400">No documents uploaded yet.</p>
            <p className="text-xs text-slate-500 mt-1">Upload a PDF above to begin extracting chunks and indexing.</p>
          </div>
        ) : filteredAndSortedDocs.length === 0 ? (
          <div className="text-center py-12 px-4 rounded-lg bg-slate-900/40 border border-white/5">
            <Search className="w-10 h-10 text-slate-500 mx-auto mb-3" />
            <h3 className="text-sm font-semibold text-slate-300">
              No documents matching &quot;{activeSearchQuery}&quot;
            </h3>
            <p className="text-xs text-slate-500 mt-1">
              Check the filename spelling or clear your search query to see all documents.
            </p>
            <button
              onClick={handleClearSearch}
              className="mt-3 btn btn-secondary text-xs py-1.5 px-3 inline-flex items-center gap-1.5"
            >
              <X className="w-3.5 h-3.5" />
              <span>Reset Search</span>
            </button>
          </div>
        ) : (
          <div className="overflow-x-auto">
            <table className="w-full text-left text-sm">
              <thead className="text-xs uppercase text-slate-400 border-b border-white/10 bg-slate-900/40">
                <tr>
                  <th className="py-2.5 px-3">Filename</th>
                  <th className="py-2.5 px-3">File Size</th>
                  <th className="py-2.5 px-3">Pages / Chunks</th>
                  <th className="py-2.5 px-3">Upload Date</th>
                  <th className="py-2.5 px-3">Vector Index Status</th>
                  <th className="py-2.5 px-3 text-right">Actions</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-white/5">
                {filteredAndSortedDocs.map((doc) => {
                  const docId = doc.document_id || doc.id;
                  const isSelected = docId === selectedDocId;
                  const isIndexing = indexingId === docId;
                  const bytes = doc.file_size_bytes || doc.file_size || 0;
                  const formattedSize = formatFileSize(bytes);
                  const uploadDate = formatUploadDate(doc);
                  const isIndexed = doc.is_indexed || (doc.indexing_status || doc.status) === 'indexed';

                  const pageCount = doc.total_pages || doc.page_count;
                  const chunkCount = doc.indexed_chunks || doc.total_chunks || doc.chunk_count;

                  return (
                    <tr
                      key={docId}
                      onClick={() => setSelectedDocId(docId)}
                      className={`cursor-pointer transition-colors ${
                        isSelected ? 'bg-indigo-600/15 border-l-2 border-indigo-500' : 'hover:bg-white/5'
                      }`}
                    >
                      <td className="py-3 px-3 font-medium text-white">
                        <div className="flex items-center gap-2">
                          <FileCode className="w-4 h-4 text-indigo-400 flex-shrink-0" />
                          <span className="truncate max-w-[200px] md:max-w-[260px]" title={doc.filename}>
                            {doc.filename}
                          </span>
                        </div>
                      </td>
                      <td className="py-3 px-3 text-slate-300 text-xs font-mono">
                        {formattedSize}
                      </td>
                      <td className="py-3 px-3 text-slate-300 text-xs">
                        <div className="flex items-center gap-1.5">
                          {pageCount !== undefined && pageCount !== null ? (
                            <span className="inline-flex items-center gap-1">
                              <FileText className="w-3 h-3 text-slate-400" />
                              <span>{pageCount} {pageCount === 1 ? 'page' : 'pages'}</span>
                            </span>
                          ) : (
                            <span className="text-slate-500">—</span>
                          )}
                          {chunkCount !== undefined && chunkCount !== null && (
                            <>
                              <span className="text-slate-600">•</span>
                              <span className="inline-flex items-center gap-1 text-slate-400">
                                <Layers className="w-3 h-3 text-slate-500" />
                                <span>{chunkCount} chunks</span>
                              </span>
                            </>
                          )}
                        </div>
                      </td>
                      <td className="py-3 px-3 text-slate-400 text-xs whitespace-nowrap">
                        <div className="flex items-center gap-1.5">
                          <Calendar className="w-3 h-3 text-slate-500" />
                          <span>{uploadDate}</span>
                        </div>
                      </td>
                      <td className="py-3 px-3">
                        {renderStatusBadge(doc)}
                      </td>
                      <td className="py-3 px-3 text-right space-x-2" onClick={(e) => e.stopPropagation()}>
                        {onInspectDocument && isIndexed && (
                          <button
                            onClick={() => onInspectDocument(doc)}
                            className="btn btn-secondary text-xs py-1 px-2.5 inline-flex items-center gap-1"
                            title="Inspect Chunks in Vectorstore"
                          >
                            <Eye className="w-3 h-3 text-indigo-400" />
                            <span>Inspect</span>
                          </button>
                        )}
                        {!isIndexed ? (
                          <button
                            onClick={() => handleIndexDocument(docId)}
                            disabled={isIndexing}
                            className="btn btn-primary text-xs py-1 px-2.5 inline-flex items-center gap-1"
                          >
                            {isIndexing ? (
                              <>
                                <span className="w-3 h-3 border-2 border-white border-t-transparent rounded-full animate-spin" />
                                <span>Embedding...</span>
                              </>
                            ) : (
                              <>
                                <Database className="w-3 h-3" />
                                <span>Index</span>
                              </>
                            )}
                          </button>
                        ) : (
                          <button
                            onClick={() => handleDeleteIndex(docId)}
                            className="btn btn-secondary text-xs py-1 px-2.5 text-rose-400 hover:text-rose-300 border-rose-800/40 hover:bg-rose-950/30 inline-flex items-center gap-1"
                            title="Delete vector embeddings"
                          >
                            <Trash2 className="w-3 h-3" />
                            <span>Delete</span>
                          </button>
                        )}
                      </td>
                    </tr>
                  );
                })}
              </tbody>
            </table>
          </div>
        )}
      </div>

      {/* Chunk Previews for Selected Document */}
      {previewsToShow.length > 0 && (
        <div className="glass-panel p-5">
          <h3 className="font-bold text-sm text-white mb-3 flex items-center gap-2">
            <Search className="w-4 h-4 text-indigo-400" />
            <span>Extracted Chunks Preview for &apos;{activeDoc?.filename || 'Document'}&apos;</span>
          </h3>
          <div className="grid grid-cols-1 md:grid-cols-2 gap-3">
            {previewsToShow.map((chunk, idx) => (
              <div
                key={idx}
                className="p-3 bg-slate-900/60 border border-white/5 rounded-lg text-xs hover:border-indigo-500/40 transition-all"
              >
                <div className="flex items-center justify-between text-slate-400 mb-1.5 font-mono">
                  <span>Chunk #{chunk.chunk_index}</span>
                  <span className="bg-white/10 px-1.5 py-0.5 rounded text-[10px]">Page {chunk.page_number}</span>
                </div>
                <p className="text-slate-300 line-clamp-3 leading-relaxed">{chunk.preview_text}</p>
                <div className="mt-2 text-[10px] text-slate-500">{chunk.char_count} characters</div>
              </div>
            ))}
          </div>
        </div>
      )}
    </div>
  );
}
