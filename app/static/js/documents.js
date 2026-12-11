/**
 * Document Management Library & 4-Tab Document Details Page.
 */

import { api, uploadDocumentsWithProgress } from "./api.js";
import {
    debounce,
    escapeHtml,
    formatBytes,
    formatDateTime,
    formatNumber,
    getIndexBadge,
    getProcessBadge,
    showConfirmDialog,
    showToast,
} from "./utils.js";

const ALLOWED_EXTS = [".pdf", ".docx", ".txt", ".csv", ".xlsx"];

export async function renderDocumentsPage(container, ctx) {
    let selectedFiles = [];
    let allDocuments = [];
    let currentPage = 1;
    const pageSize = 15;

    container.innerHTML = `
        <!-- Upload Section -->
        <section class="card">
            <div class="card-header">
                <div>
                    <h2 class="card-title">Upload Documents</h2>
                    <p class="card-subtitle">Drag &amp; drop or browse multiple files (PDF, DOCX, TXT, CSV, XLSX · Max ${ctx.state.maxUploadMb || 25} MB).</p>
                </div>
                <div class="toolbar-group">
                    <span class="badge">PDF</span>
                    <span class="badge">DOCX</span>
                    <span class="badge">TXT</span>
                    <span class="badge">CSV</span>
                    <span class="badge">XLSX</span>
                </div>
            </div>

            <div id="doc-dropzone" class="dropzone" tabindex="0" role="button" aria-label="Drop files or click to browse">
                <input id="doc-file-input" type="file" multiple accept=".pdf,.docx,.txt,.csv,.xlsx" hidden />
                <div class="dropzone-icon" aria-hidden="true">↑</div>
                <p class="dropzone-title">Drop files here to ingest</p>
                <p class="dropzone-hint">Files are validated, cleaned, and chunked automatically</p>
                <button id="doc-browse-btn" type="button" class="btn btn-primary">Browse Files</button>
            </div>

            <div id="doc-queue-panel" class="selected-queue hidden">
                <div class="toolbar" style="margin-bottom:0;">
                    <strong id="doc-queue-label">0 files selected</strong>
                    <div class="toolbar-group">
                        <label class="checkbox-inline" title="Replace previously uploaded copy when SHA-256 hash matches">
                            <input id="doc-replace-existing" type="checkbox" />
                            <span>Replace duplicates</span>
                        </label>
                        <button id="doc-clear-queue-btn" type="button" class="btn btn-ghost btn-sm">Clear</button>
                        <button id="doc-upload-btn" type="button" class="btn btn-primary btn-sm">Upload &amp; Process</button>
                    </div>
                </div>
                <ul id="doc-queue-list" class="queue-list"></ul>
                <div id="doc-upload-progress-wrap" class="progress-bar-wrap hidden">
                    <div id="doc-upload-progress-fill" class="progress-bar-fill"></div>
                </div>
            </div>

            <div id="doc-upload-results" class="alert hidden" style="margin-top:0.85rem;"></div>
        </section>

        <!-- Document Library -->
        <section class="card">
            <div class="card-header">
                <div>
                    <h2 class="card-title">Document Library</h2>
                    <p class="card-subtitle">Filter, inspect, index, or remove uploaded documents.</p>
                </div>
                <button id="docs-refresh-btn" type="button" class="btn btn-secondary btn-sm">Refresh</button>
            </div>

            <div class="toolbar">
                <div class="toolbar-group">
                    <input id="doc-search-filter" type="search" class="form-input filter-input" placeholder="Search by document name..." aria-label="Search documents by name" />
                    <select id="doc-type-filter" class="form-select filter-select" aria-label="Filter by file type">
                        <option value="">All Formats</option>
                        <option value="pdf">PDF</option>
                        <option value="docx">DOCX</option>
                        <option value="txt">TXT</option>
                        <option value="csv">CSV</option>
                        <option value="xlsx">XLSX</option>
                    </select>
                    <select id="doc-index-filter" class="form-select filter-select" aria-label="Filter by indexing status">
                        <option value="">All Indexing States</option>
                        <option value="indexed">Indexed</option>
                        <option value="not_indexed">Pending Index</option>
                        <option value="failed">Index Failed</option>
                    </select>
                </div>
                <div class="toolbar-group">
                    <select id="doc-sort-select" class="form-select filter-select" aria-label="Sort documents">
                        <option value="date_desc">Newest First</option>
                        <option value="date_asc">Oldest First</option>
                        <option value="name_asc">Name (A–Z)</option>
                        <option value="name_desc">Name (Z–A)</option>
                    </select>
                </div>
            </div>

            <div id="docs-table-container">
                <div class="empty-state"><span class="spinner"></span></div>
            </div>
        </section>
    `;

    const dropzone = container.querySelector("#doc-dropzone");
    const fileInput = container.querySelector("#doc-file-input");
    const browseBtn = container.querySelector("#doc-browse-btn");
    const queuePanel = container.querySelector("#doc-queue-panel");
    const queueLabel = container.querySelector("#doc-queue-label");
    const queueList = container.querySelector("#doc-queue-list");
    const clearQueueBtn = container.querySelector("#doc-clear-queue-btn");
    const uploadBtn = container.querySelector("#doc-upload-btn");
    const progressWrap = container.querySelector("#doc-upload-progress-wrap");
    const progressFill = container.querySelector("#doc-upload-progress-fill");
    const uploadResultsBox = container.querySelector("#doc-upload-results");

    const searchInput = container.querySelector("#doc-search-filter");
    const typeFilter = container.querySelector("#doc-type-filter");
    const indexFilter = container.querySelector("#doc-index-filter");
    const sortSelect = container.querySelector("#doc-sort-select");
    const tableContainer = container.querySelector("#docs-table-container");

    function renderQueue() {
        if (selectedFiles.length === 0) {
            queuePanel.classList.add("hidden");
            queueList.innerHTML = "";
            return;
        }
        queuePanel.classList.remove("hidden");
        queueLabel.textContent = `${selectedFiles.length} file(s) queued`;
        queueList.innerHTML = selectedFiles
            .map((file, idx) => {
                const ext = file.name.includes(".") ? `.${file.name.split(".").pop().toLowerCase()}` : "";
                const validExt = ALLOWED_EXTS.includes(ext);
                const maxBytes = (ctx.state.maxUploadMb || 25) * 1024 * 1024;
                let note = formatBytes(file.size);
                if (!validExt) note += " · Unsupported extension";
                else if (file.size === 0) note += " · Empty file";
                else if (file.size > maxBytes) note += " · Exceeds size limit";

                return `
                    <li class="queue-item">
                        <div>
                            <div class="item-title">${escapeHtml(file.name)}</div>
                            <div class="item-meta">${escapeHtml(note)}</div>
                        </div>
                        <button type="button" class="btn btn-ghost btn-sm" data-rm-queue="${idx}">Remove</button>
                    </li>
                `;
            })
            .join("");
    }

    function addFiles(incoming) {
        uploadResultsBox.classList.add("hidden");
        for (const f of Array.from(incoming || [])) {
            const dup = selectedFiles.some(
                (x) => x.name === f.name && x.size === f.size && x.lastModified === f.lastModified
            );
            if (!dup) selectedFiles.push(f);
        }
        renderQueue();
    }

    function getFilteredDocs() {
        const q = searchInput.value.trim().toLowerCase();
        const fType = typeFilter.value;
        const fIdx = indexFilter.value;
        const sort = sortSelect.value;

        const filtered = allDocuments.filter((doc) => {
            if (q && !doc.document_name.toLowerCase().includes(q)) return false;
            if (fType && doc.file_type.toLowerCase() !== fType) return false;
            if (fIdx && doc.indexing_status !== fIdx) return false;
            return true;
        });

        filtered.sort((a, b) => {
            if (sort === "date_asc") return new Date(a.uploaded_at) - new Date(b.uploaded_at);
            if (sort === "name_asc") return a.document_name.localeCompare(b.document_name);
            if (sort === "name_desc") return b.document_name.localeCompare(a.document_name);
            return new Date(b.uploaded_at) - new Date(a.uploaded_at);
        });
        return filtered;
    }

    function renderTable() {
        const docs = getFilteredDocs();
        if (allDocuments.length === 0) {
            tableContainer.innerHTML = `
                <div class="empty-state">
                    <p class="empty-state-title">No documents in your library</p>
                    <p class="empty-state-desc">Upload files above to extract text and prepare chunks.</p>
                </div>
            `;
            return;
        }
        if (docs.length === 0) {
            tableContainer.innerHTML = `
                <div class="empty-state">
                    <p class="empty-state-title">No documents match your filters</p>
                    <p class="empty-state-desc">Adjust the search term or dropdown filters above.</p>
                </div>
            `;
            return;
        }

        const totalPages = Math.max(1, Math.ceil(docs.length / pageSize));
        if (currentPage > totalPages) currentPage = totalPages;
        const start = (currentPage - 1) * pageSize;
        const pageDocs = docs.slice(start, start + pageSize);

        tableContainer.innerHTML = `
            <div class="table-wrap">
                <table class="data-table">
                    <thead>
                        <tr>
                            <th>Document</th>
                            <th>Type</th>
                            <th>Uploaded</th>
                            <th>Size</th>
                            <th>Processing</th>
                            <th>Indexing</th>
                            <th>Chunks</th>
                            <th class="text-right">Actions</th>
                        </tr>
                    </thead>
                    <tbody>
                        ${pageDocs
                            .map(
                                (doc) => `
                            <tr>
                                <td>
                                    <div class="item-title">
                                        ${escapeHtml(doc.document_name)}
                                        ${doc.ocr_applied ? `<span class="badge info" style="margin-left:0.35rem;">OCR</span>` : ""}
                                        ${doc.duplicate_of_document_id ? `<span class="badge warn" style="margin-left:0.35rem;">Duplicate</span>` : ""}
                                    </div>
                                    ${
                                        doc.error_message || doc.indexing_error
                                            ? `<div class="item-meta">${escapeHtml(doc.error_message || doc.indexing_error)}</div>`
                                            : ""
                                    }
                                </td>
                                <td><span class="badge">${escapeHtml(doc.file_type.toUpperCase())}</span></td>
                                <td>${escapeHtml(formatDateTime(doc.uploaded_at))}</td>
                                <td>${escapeHtml(formatBytes(doc.file_size_bytes))}</td>
                                <td>${getProcessBadge(doc.status)}</td>
                                <td>${getIndexBadge(doc.indexing_status)}</td>
                                <td>${formatNumber(doc.chunk_count)}</td>
                                <td class="text-right">
                                    <div class="row-actions">
                                        <button type="button" class="btn btn-secondary btn-sm" data-view-doc="${escapeHtml(doc.document_id)}" data-tab="overview">Details</button>
                                        <button type="button" class="btn btn-ghost btn-sm" data-view-doc="${escapeHtml(doc.document_id)}" data-tab="text">Text</button>
                                        <button type="button" class="btn btn-ghost btn-sm" data-view-doc="${escapeHtml(doc.document_id)}" data-tab="chunks">Chunks</button>
                                        ${
                                            doc.status === "processed"
                                                ? `<button type="button" class="btn btn-primary btn-sm" data-idx-doc="${escapeHtml(doc.document_id)}" data-idx-name="${escapeHtml(doc.document_name)}">
                                                    ${doc.indexing_status === "indexed" ? "Re-index" : "Index"}
                                                   </button>`
                                                : ""
                                        }
                                        <button type="button" class="btn btn-danger btn-sm" data-del-doc="${escapeHtml(doc.document_id)}" data-del-name="${escapeHtml(doc.document_name)}">Delete</button>
                                    </div>
                                </td>
                            </tr>`
                            )
                            .join("")}
                    </tbody>
                </table>
            </div>
            ${
                totalPages > 1
                    ? `<div class="toolbar" style="margin-top:0.9rem;margin-bottom:0;">
                        <span class="item-meta">Page ${currentPage} of ${totalPages} (${docs.length} documents)</span>
                        <div class="toolbar-group">
                            <button type="button" class="btn btn-secondary btn-sm" id="docs-prev-page" ${currentPage <= 1 ? "disabled" : ""}>Previous</button>
                            <button type="button" class="btn btn-secondary btn-sm" id="docs-next-page" ${currentPage >= totalPages ? "disabled" : ""}>Next</button>
                        </div>
                       </div>`
                    : ""
            }
        `;

        tableContainer.querySelector("#docs-prev-page")?.addEventListener("click", () => {
            if (currentPage > 1) {
                currentPage -= 1;
                renderTable();
            }
        });
        tableContainer.querySelector("#docs-next-page")?.addEventListener("click", () => {
            if (currentPage < totalPages) {
                currentPage += 1;
                renderTable();
            }
        });
    }

    async function loadDocuments() {
        try {
            const data = await api.listDocuments();
            allDocuments = data.documents || [];
            renderTable();
            ctx.refreshTopbar();
        } catch (err) {
            tableContainer.innerHTML = `<div class="alert alert-error">${escapeHtml(err.message)}</div>`;
        }
    }

    browseBtn.addEventListener("click", (e) => {
        e.stopPropagation();
        fileInput.click();
    });
    dropzone.addEventListener("click", () => fileInput.click());
    dropzone.addEventListener("keydown", (e) => {
        if (e.key === "Enter" || e.key === " ") {
            e.preventDefault();
            fileInput.click();
        }
    });
    fileInput.addEventListener("change", (e) => addFiles(e.target.files));
    dropzone.addEventListener("dragover", (e) => {
        e.preventDefault();
        dropzone.classList.add("drag-over");
    });
    dropzone.addEventListener("dragleave", () => dropzone.classList.remove("drag-over"));
    dropzone.addEventListener("drop", (e) => {
        e.preventDefault();
        dropzone.classList.remove("drag-over");
        addFiles(e.dataTransfer?.files);
    });

    queueList.addEventListener("click", (e) => {
        const rm = e.target.closest("[data-rm-queue]");
        if (!rm) return;
        selectedFiles.splice(Number(rm.getAttribute("data-rm-queue")), 1);
        renderQueue();
    });

    clearQueueBtn.addEventListener("click", () => {
        selectedFiles = [];
        fileInput.value = "";
        renderQueue();
    });

    uploadBtn.addEventListener("click", async () => {
        if (selectedFiles.length === 0) return;
        uploadBtn.disabled = true;
        uploadBtn.textContent = "Processing...";
        clearQueueBtn.disabled = true;
        progressWrap.classList.remove("hidden");
        progressFill.style.width = "10%";
        uploadResultsBox.classList.add("hidden");

        try {
            const replaceExisting = Boolean(container.querySelector("#doc-replace-existing")?.checked);
            const res = await uploadDocumentsWithProgress(
                selectedFiles,
                (pct) => {
                    progressFill.style.width = `${Math.max(10, pct)}%`;
                },
                replaceExisting
            );
            const lines = (res.results || []).map((r) => {
                if (r.status === "processed") {
                    const ocrSuffix = r.ocr_applied ? " · OCR applied" : "";
                    return `<li><strong>${escapeHtml(r.document_name)}</strong>: Processed (${r.chunk_count} chunks${ocrSuffix})</li>`;
                }
                if (r.status === "duplicate") {
                    return `<li><strong>${escapeHtml(r.document_name)}</strong>: Duplicate detected (${escapeHtml(r.error_message || "already uploaded")})</li>`;
                }
                return `<li><strong>${escapeHtml(r.document_name)}</strong>: ${escapeHtml(r.error_message || r.status)}</li>`;
            });
            uploadResultsBox.className = `alert ${res.failed_count > 0 ? "alert-warning" : "alert-info"}`;
            uploadResultsBox.innerHTML = `<strong>${escapeHtml(res.message)}</strong><ul style="margin-top:0.4rem;padding-left:1.2rem;">${lines.join("")}</ul>`;
            uploadResultsBox.classList.remove("hidden");

            selectedFiles = [];
            fileInput.value = "";
            renderQueue();
            showToast(res.message || "Upload complete.", res.failed_count > 0 ? "warning" : "success");
            await loadDocuments();
        } catch (err) {
            uploadResultsBox.className = "alert alert-error";
            uploadResultsBox.textContent = err.message;
            uploadResultsBox.classList.remove("hidden");
            showToast(err.message, "error");
        } finally {
            uploadBtn.disabled = false;
            uploadBtn.textContent = "Upload & Process";
            clearQueueBtn.disabled = false;
            setTimeout(() => progressWrap.classList.add("hidden"), 600);
        }
    });

    container.querySelector("#docs-refresh-btn").addEventListener("click", loadDocuments);
    searchInput.addEventListener("input", debounce(() => { currentPage = 1; renderTable(); }, 200));
    typeFilter.addEventListener("change", () => { currentPage = 1; renderTable(); });
    indexFilter.addEventListener("change", () => { currentPage = 1; renderTable(); });
    sortSelect.addEventListener("change", () => { currentPage = 1; renderTable(); });

    tableContainer.addEventListener("click", async (e) => {
        const viewBtn = e.target.closest("[data-view-doc]");
        if (viewBtn) {
            ctx.state.docDetailsTab = viewBtn.getAttribute("data-tab") || "overview";
            ctx.navigate(`documents/${viewBtn.getAttribute("data-view-doc")}`);
            return;
        }

        const idxBtn = e.target.closest("[data-idx-doc]");
        if (idxBtn) {
            const id = idxBtn.getAttribute("data-idx-doc");
            const name = idxBtn.getAttribute("data-idx-name");
            idxBtn.disabled = true;
            idxBtn.textContent = "Indexing...";
            try {
                const res = await api.indexDocument(id);
                showToast(`Indexed '${name}' (${res.indexed_chunk_count} chunks).`, "success");
                await loadDocuments();
            } catch (err) {
                showToast(err.message, "error");
                idxBtn.disabled = false;
                idxBtn.textContent = "Index";
            }
            return;
        }

        const delBtn = e.target.closest("[data-del-doc]");
        if (delBtn) {
            const id = delBtn.getAttribute("data-del-doc");
            const name = delBtn.getAttribute("data-del-name");
            const confirmed = await showConfirmDialog({
                title: "Delete Document",
                message: `Delete '${name}' permanently? This removes the original file, extracted chunks, and ChromaDB vectors.`,
                confirmLabel: "Delete Document",
                dangerous: true,
            });
            if (!confirmed) return;

            try {
                await api.deleteDocument(id);
                showToast(`Deleted '${name}'.`, "success");
                await loadDocuments();
            } catch (err) {
                showToast(err.message, "error");
            }
        }
    });

    await loadDocuments();
}

/**
 * Dedicated Document Details Page with 4 Tabs: Overview, Extracted Text, Chunks, Metadata.
 */
export async function renderDocumentDetailsPage(container, ctx, documentId) {
    let activeTab = ctx.state.docDetailsTab || "overview";
    ctx.state.docDetailsTab = "overview";

    container.innerHTML = `
        <div class="card">
            <div class="empty-state">
                <span class="spinner"></span>
                <p class="empty-state-desc" style="margin-top:0.6rem;">Loading document details...</p>
            </div>
        </div>
    `;

    let detail;
    let chunksData = null;
    try {
        detail = await api.getDocument(documentId);
    } catch (err) {
        container.innerHTML = `
            <div class="card">
                <div class="alert alert-error">${escapeHtml(err.message)}</div>
                <button type="button" id="back-docs-btn" class="btn btn-secondary" style="margin-top:1rem;">Back to Documents</button>
            </div>
        `;
        container.querySelector("#back-docs-btn")?.addEventListener("click", () => ctx.navigate("documents"));
        return;
    }

    ctx.setBreadcrumb(`DocuMind AI / Documents / ${detail.document_name}`, detail.document_name);

    async function ensureChunksLoaded() {
        if (chunksData === null) {
            chunksData = await api.getDocumentChunks(documentId);
        }
        return chunksData;
    }

    async function renderTabContent() {
        const panel = container.querySelector("#doc-detail-tab-panel");
        if (!panel) return;

        if (activeTab === "overview") {
            panel.innerHTML = `
                <div class="grid-4" style="margin-bottom:1rem;">
                    <div class="stat-card">
                        <span class="stat-label">Extracted Chars</span>
                        <strong class="stat-value">${formatNumber(detail.extracted_char_count)}</strong>
                        <span class="stat-hint">${formatNumber(detail.cleaned_char_count)} cleaned</span>
                    </div>
                    <div class="stat-card">
                        <span class="stat-label">Total Chunks</span>
                        <strong class="stat-value">${formatNumber(detail.chunk_count)}</strong>
                        <span class="stat-hint">${formatNumber(detail.indexed_chunk_count)} indexed</span>
                    </div>
                    <div class="stat-card">
                        <span class="stat-label">File Size</span>
                        <strong class="stat-value stat-value-sm">${escapeHtml(formatBytes(detail.file_size_bytes))}</strong>
                        <span class="stat-hint">${escapeHtml(detail.file_type.toUpperCase())}</span>
                    </div>
                    <div class="stat-card">
                        <span class="stat-label">Uploaded</span>
                        <strong class="stat-value stat-value-sm">${escapeHtml(formatDateTime(detail.uploaded_at))}</strong>
                        <span class="stat-hint">${detail.page_count ? `${detail.page_count} page(s)` : detail.sheet_names?.length ? `${detail.sheet_names.length} sheet(s)` : "Single stream"}</span>
                    </div>
                </div>
                ${
                    detail.error_message || detail.indexing_error
                        ? `<div class="alert alert-error" style="margin-bottom:1rem;">${escapeHtml(detail.error_message || detail.indexing_error)}</div>`
                        : ""
                }
                <div>
                    <h3 class="card-title" style="margin-bottom:0.5rem;">Text Preview</h3>
                    <pre class="code-viewer">${escapeHtml(detail.extracted_text_preview || "No extractable text available.")}</pre>
                </div>
            `;
            return;
        }

        if (activeTab === "text") {
            panel.innerHTML = `
                <h3 class="card-title" style="margin-bottom:0.5rem;">Full Cleaned Extracted Text</h3>
                <pre class="code-viewer">${escapeHtml(detail.extracted_text || "No extracted text available.")}</pre>
            `;
            return;
        }

        if (activeTab === "chunks") {
            panel.innerHTML = `<div class="empty-state"><span class="spinner"></span></div>`;
            try {
                const cData = await ensureChunksLoaded();
                if (!cData.chunks || cData.chunks.length === 0) {
                    panel.innerHTML = `<div class="empty-state"><p class="empty-state-title">No chunks generated</p></div>`;
                    return;
                }
                panel.innerHTML = `
                    <p class="card-subtitle" style="margin-bottom:0.8rem;">Showing ${cData.total_chunks} chunk(s) preserved with source metadata.</p>
                    <div class="simple-list">
                        ${cData.chunks
                            .map((chunk) => {
                                const tags = [`Chunk #${chunk.chunk_index}`, `${chunk.chunk_text.length} chars`];
                                if (chunk.page_number != null) tags.push(`Page ${chunk.page_number}`);
                                if (chunk.sheet_name) tags.push(`Sheet: ${chunk.sheet_name}`);
                                return `
                                    <div class="result-card">
                                        <div class="toolbar-group">
                                            ${tags.map((t) => `<span class="badge">${escapeHtml(t)}</span>`).join("")}
                                        </div>
                                        <pre class="code-viewer" style="max-height:220px;">${escapeHtml(chunk.chunk_text)}</pre>
                                    </div>
                                `;
                            })
                            .join("")}
                    </div>
                `;
            } catch (err) {
                panel.innerHTML = `<div class="alert alert-error">${escapeHtml(err.message)}</div>`;
            }
            return;
        }

        if (activeTab === "metadata") {
            const metadataSummary = {
                document_id: detail.document_id,
                document_name: detail.document_name,
                file_type: detail.file_type,
                file_size_bytes: detail.file_size_bytes,
                uploaded_at: detail.uploaded_at,
                status: detail.status,
                extraction_status: detail.extraction_status,
                indexing_status: detail.indexing_status,
                indexed_chunk_count: detail.indexed_chunk_count,
                indexed_at: detail.indexed_at,
                page_count: detail.page_count,
                sheet_names: detail.sheet_names,
                extracted_char_count: detail.extracted_char_count,
                cleaned_char_count: detail.cleaned_char_count,
                chunk_count: detail.chunk_count,
                segments: (detail.segments || []).map((s) => ({
                    page_number: s.page_number,
                    sheet_name: s.sheet_name,
                    extraction_status: s.extraction_status,
                    chars: (s.extracted_text || "").length,
                    error_message: s.error_message,
                })),
            };
            panel.innerHTML = `
                <h3 class="card-title" style="margin-bottom:0.5rem;">Structured Document &amp; Segment Metadata</h3>
                <pre class="code-viewer">${escapeHtml(JSON.stringify(metadataSummary, null, 2))}</pre>
            `;
        }
    }

    container.innerHTML = `
        <div class="card">
            <div class="card-header">
                <div>
                    <div class="toolbar-group" style="margin-bottom:0.45rem;">
                        <button id="detail-back-btn" type="button" class="btn btn-secondary btn-sm">← Back to Documents</button>
                        ${getProcessBadge(detail.status)}
                        ${getIndexBadge(detail.indexing_status)}
                    </div>
                    <h2 class="card-title">${escapeHtml(detail.document_name)}</h2>
                    <p class="card-subtitle">Document ID: <code>${escapeHtml(detail.document_id)}</code></p>
                </div>
                <div class="toolbar-group">
                    ${
                        detail.status === "processed"
                            ? `<button id="detail-index-btn" type="button" class="btn btn-primary btn-sm">
                                ${detail.indexing_status === "indexed" ? "Re-index Document" : "Index Document"}
                               </button>`
                            : ""
                    }
                    <button id="detail-delete-btn" type="button" class="btn btn-danger btn-sm">Delete Document</button>
                </div>
            </div>

            <div class="tabs-bar" role="tablist">
                <button type="button" class="tab-btn ${activeTab === "overview" ? "active" : ""}" data-detail-tab="overview">Overview</button>
                <button type="button" class="tab-btn ${activeTab === "text" ? "active" : ""}" data-detail-tab="text">Extracted Text</button>
                <button type="button" class="tab-btn ${activeTab === "chunks" ? "active" : ""}" data-detail-tab="chunks">Chunks</button>
                <button type="button" class="tab-btn ${activeTab === "metadata" ? "active" : ""}" data-detail-tab="metadata">Metadata</button>
            </div>

            <div id="doc-detail-tab-panel"></div>
        </div>
    `;

    container.querySelector("#detail-back-btn").addEventListener("click", () => ctx.navigate("documents"));

    container.querySelectorAll("[data-detail-tab]").forEach((btn) => {
        btn.addEventListener("click", () => {
            activeTab = btn.getAttribute("data-detail-tab");
            container.querySelectorAll("[data-detail-tab]").forEach((b) => b.classList.remove("active"));
            btn.classList.add("active");
            renderTabContent();
        });
    });

    container.querySelector("#detail-index-btn")?.addEventListener("click", async (e) => {
        const btn = e.currentTarget;
        btn.disabled = true;
        btn.textContent = "Indexing...";
        try {
            const res = await api.indexDocument(documentId);
            showToast(`Indexed '${detail.document_name}' (${res.indexed_chunk_count} chunks).`, "success");
            ctx.refreshTopbar();
            await renderDocumentDetailsPage(container, ctx, documentId);
        } catch (err) {
            showToast(err.message, "error");
            btn.disabled = false;
            btn.textContent = "Index Document";
        }
    });

    container.querySelector("#detail-delete-btn").addEventListener("click", async () => {
        const confirmed = await showConfirmDialog({
            title: "Delete Document",
            message: `Delete '${detail.document_name}' permanently?`,
            confirmLabel: "Delete",
            dangerous: true,
        });
        if (!confirmed) return;
        try {
            await api.deleteDocument(documentId);
            showToast(`Deleted '${detail.document_name}'.`, "success");
            ctx.refreshTopbar();
            ctx.navigate("documents");
        } catch (err) {
            showToast(err.message, "error");
        }
    });

    await renderTabContent();
}
