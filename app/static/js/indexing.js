/**
 * Dedicated Indexing Management Page — ChromaDB vectors, batch indexing, and per-doc control.
 */

import { api } from "./api.js";
import {
    escapeHtml,
    formatDateTime,
    formatNumber,
    getIndexBadge,
    getProcessBadge,
    showConfirmDialog,
    showToast,
} from "./utils.js";

export async function renderIndexingPage(container, ctx) {
    let indexingInProgress = false;

    container.innerHTML = `
        <div class="card">
            <div class="empty-state">
                <span class="spinner"></span>
                <p class="empty-state-desc" style="margin-top:0.6rem;">Loading indexing metrics...</p>
            </div>
        </div>
    `;

    async function loadAndRender() {
        try {
            const [idxStatus, vecStats, docsRes] = await Promise.all([
                api.getIndexingStatus(),
                api.getVectorStoreStats(),
                api.listDocuments(),
            ]);

            const docs = docsRes.documents || [];

            container.innerHTML = `
                <section class="grid-stats">
                    <div class="stat-card">
                        <span class="stat-label">Total Documents</span>
                        <strong class="stat-value">${formatNumber(idxStatus.total_documents)}</strong>
                    </div>
                    <div class="stat-card">
                        <span class="stat-label">Indexed</span>
                        <strong class="stat-value">${formatNumber(idxStatus.indexed_documents)}</strong>
                    </div>
                    <div class="stat-card">
                        <span class="stat-label">Pending</span>
                        <strong class="stat-value">${formatNumber(idxStatus.not_indexed_documents)}</strong>
                    </div>
                    <div class="stat-card">
                        <span class="stat-label">Failed</span>
                        <strong class="stat-value">${formatNumber(idxStatus.failed_documents)}</strong>
                    </div>
                    <div class="stat-card">
                        <span class="stat-label">Stored Chunks</span>
                        <strong class="stat-value">${formatNumber(vecStats.total_stored_chunks)}</strong>
                        <span class="stat-hint">${formatNumber(idxStatus.total_chunks_available)} total available</span>
                    </div>
                    <div class="stat-card">
                        <span class="stat-label">Collection Status</span>
                        <strong class="stat-value stat-value-sm">${vecStats.status === "ready" ? "Ready" : escapeHtml(vecStats.status)}</strong>
                        <span class="stat-hint">${escapeHtml(vecStats.collection_name)}</span>
                    </div>
                </section>

                <section class="card">
                    <div class="card-header">
                        <div>
                            <h2 class="card-title">Embedding &amp; Vector Store Configuration</h2>
                            <p class="card-subtitle">
                                Model: <strong>${escapeHtml(vecStats.embedding_model)}</strong> ·
                                Dimension: <strong>${vecStats.embedding_dimension}</strong> ·
                                Distance: <strong>${escapeHtml(vecStats.distance_metric)}</strong> ·
                                Device: <strong>${escapeHtml(vecStats.device)}</strong>
                            </p>
                        </div>
                        <div class="toolbar-group">
                            <button id="idx-refresh-btn" type="button" class="btn btn-secondary">Refresh</button>
                            <button id="idx-all-btn" type="button" class="btn btn-primary" ${docs.length === 0 ? "disabled" : ""}>
                                Index All Documents
                            </button>
                        </div>
                    </div>

                    <div id="idx-progress-banner" class="alert alert-info hidden" style="margin-bottom:1rem;"></div>

                    ${
                        docs.length === 0
                            ? `<div class="empty-state">
                                <p class="empty-state-title">No uploaded documents to index</p>
                                <p class="empty-state-desc">Upload documents first, then return here to generate embeddings.</p>
                               </div>`
                            : `<div class="table-wrap">
                                <table class="data-table">
                                    <thead>
                                        <tr>
                                            <th>Document</th>
                                            <th>Type</th>
                                            <th>Processing</th>
                                            <th>Indexing</th>
                                            <th>Chunks (Indexed)</th>
                                            <th>Last Indexed</th>
                                            <th class="text-right">Actions</th>
                                        </tr>
                                    </thead>
                                    <tbody>
                                        ${docs
                                            .map(
                                                (doc) => `
                                            <tr>
                                                <td>
                                                    <div class="item-title">${escapeHtml(doc.document_name)}</div>
                                                    ${
                                                        doc.indexing_error
                                                            ? `<div class="item-meta" style="color:#fca5a5;">Error: ${escapeHtml(doc.indexing_error)}</div>`
                                                            : ""
                                                    }
                                                </td>
                                                <td><span class="badge">${escapeHtml(doc.file_type.toUpperCase())}</span></td>
                                                <td>${getProcessBadge(doc.status)}</td>
                                                <td>${getIndexBadge(doc.indexing_status)}</td>
                                                <td>${formatNumber(doc.chunk_count)} (${formatNumber(doc.indexed_chunk_count)})</td>
                                                <td>${escapeHtml(formatDateTime(doc.indexed_at))}</td>
                                                <td class="text-right">
                                                    <div class="row-actions">
                                                        ${
                                                            doc.status === "processed"
                                                                ? `<button type="button" class="btn btn-primary btn-sm" data-idx-one="${escapeHtml(doc.document_id)}" data-idx-name="${escapeHtml(doc.document_name)}">
                                                                    ${doc.indexing_status === "indexed" ? "Re-index" : "Index"}
                                                                   </button>`
                                                                : ""
                                                        }
                                                        ${
                                                            doc.indexing_status === "indexed"
                                                                ? `<button type="button" class="btn btn-danger btn-sm" data-unidx-one="${escapeHtml(doc.document_id)}" data-unidx-name="${escapeHtml(doc.document_name)}">
                                                                    Remove Vectors
                                                                   </button>`
                                                                : ""
                                                        }
                                                        <button type="button" class="btn btn-ghost btn-sm" data-open-doc="${escapeHtml(doc.document_id)}">Details</button>
                                                    </div>
                                                </td>
                                            </tr>`
                                            )
                                            .join("")}
                                    </tbody>
                                </table>
                               </div>`
                    }
                </section>
            `;

            const banner = container.querySelector("#idx-progress-banner");
            const allBtn = container.querySelector("#idx-all-btn");

            container.querySelector("#idx-refresh-btn").addEventListener("click", loadAndRender);

            allBtn.addEventListener("click", async () => {
                if (indexingInProgress) return;
                indexingInProgress = true;
                allBtn.disabled = true;
                allBtn.innerHTML = `<span class="spinner"></span> Indexing All...`;
                banner.className = "alert alert-info";
                banner.textContent = "Generating embeddings and upserting chunks into ChromaDB...";
                banner.classList.remove("hidden");

                try {
                    const res = await api.indexAllDocuments();
                    showToast(res.message, res.failed_documents > 0 ? "warning" : "success");
                    ctx.refreshTopbar();
                    await loadAndRender();
                } catch (err) {
                    banner.className = "alert alert-error";
                    banner.textContent = err.message;
                    showToast(err.message, "error");
                } finally {
                    indexingInProgress = false;
                }
            });

            container.querySelectorAll("[data-idx-one]").forEach((btn) => {
                btn.addEventListener("click", async () => {
                    if (indexingInProgress) return;
                    indexingInProgress = true;
                    const id = btn.getAttribute("data-idx-one");
                    const name = btn.getAttribute("data-idx-name");
                    btn.disabled = true;
                    btn.textContent = "Indexing...";
                    try {
                        const res = await api.indexDocument(id);
                        showToast(`Indexed '${name}' (${res.indexed_chunk_count} vectors).`, "success");
                        ctx.refreshTopbar();
                        await loadAndRender();
                    } catch (err) {
                        showToast(err.message, "error");
                        await loadAndRender();
                    } finally {
                        indexingInProgress = false;
                    }
                });
            });

            container.querySelectorAll("[data-unidx-one]").forEach((btn) => {
                btn.addEventListener("click", async () => {
                    const id = btn.getAttribute("data-unidx-one");
                    const name = btn.getAttribute("data-unidx-name");
                    const confirmed = await showConfirmDialog({
                        title: "Remove Document Vectors",
                        message: `Remove all ChromaDB vectors for '${name}'? The original uploaded file will remain in your Documents library.`,
                        confirmLabel: "Remove Vectors",
                        dangerous: true,
                    });
                    if (!confirmed) return;

                    try {
                        const res = await api.deleteDocumentIndex(id);
                        showToast(`Removed ${res.deleted_chunks} vector(s) for '${name}'.`, "success");
                        ctx.refreshTopbar();
                        await loadAndRender();
                    } catch (err) {
                        showToast(err.message, "error");
                    }
                });
            });

            container.querySelectorAll("[data-open-doc]").forEach((btn) => {
                btn.addEventListener("click", () =>
                    ctx.navigate(`documents/${btn.getAttribute("data-open-doc")}`)
                );
            });
        } catch (err) {
            container.innerHTML = `<div class="alert alert-error">${escapeHtml(err.message)}</div>`;
        }
    }

    await loadAndRender();
}
