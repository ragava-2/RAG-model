/**
 * Dashboard Overview Page — Live statistics, recent activity, and quick actions.
 */

import { api } from "./api.js";
import {
    escapeHtml,
    formatBytes,
    formatDateTime,
    formatNumber,
    getIndexBadge,
    getProcessBadge,
} from "./utils.js";

export async function renderDashboardPage(container, ctx) {
    container.innerHTML = `
        <div class="card">
            <div class="empty-state">
                <span class="spinner"></span>
                <p class="empty-state-desc" style="margin-top:0.6rem;">Loading dashboard overview...</p>
            </div>
        </div>
    `;

    try {
        const [docsRes, idxStatus, vecStats, convsRes, llmStatus] = await Promise.all([
            api.listDocuments(),
            api.getIndexingStatus(),
            api.getVectorStoreStats(),
            api.listConversations(),
            api.getLLMStatus(),
        ]);

        const docs = docsRes.documents || [];
        const convs = convsRes.conversations || [];

        const recentDocs = docs.slice(0, 5);
        const recentConvs = convs.slice(0, 5);
        const indexingActivity = [...docs]
            .filter((d) => d.indexed_at || d.indexing_status === "failed")
            .sort((a, b) => new Date(b.indexed_at || b.uploaded_at) - new Date(a.indexed_at || a.uploaded_at))
            .slice(0, 5);

        container.innerHTML = `
            <!-- Live Statistics -->
            <section class="grid-stats" aria-label="Live knowledge base metrics">
                <div class="stat-card">
                    <span class="stat-label">Uploaded Docs</span>
                    <strong class="stat-value">${formatNumber(docsRes.total_documents)}</strong>
                    <span class="stat-hint">Phase 1 ingested</span>
                </div>
                <div class="stat-card">
                    <span class="stat-label">Indexed Docs</span>
                    <strong class="stat-value">${formatNumber(idxStatus.indexed_documents)}</strong>
                    <span class="stat-hint">${formatNumber(idxStatus.not_indexed_documents)} pending</span>
                </div>
                <div class="stat-card">
                    <span class="stat-label">Indexed Chunks</span>
                    <strong class="stat-value">${formatNumber(vecStats.total_stored_chunks)}</strong>
                    <span class="stat-hint">${escapeHtml(vecStats.distance_metric)} metric</span>
                </div>
                <div class="stat-card">
                    <span class="stat-label">Conversations</span>
                    <strong class="stat-value">${formatNumber(convsRes.total_conversations)}</strong>
                    <span class="stat-hint">SQLite persisted</span>
                </div>
                <div class="stat-card">
                    <span class="stat-label">Vector DB</span>
                    <strong class="stat-value stat-value-sm">${vecStats.status === "ready" ? "Ready" : escapeHtml(vecStats.status)}</strong>
                    <span class="stat-hint">${escapeHtml(vecStats.collection_name)}</span>
                </div>
                <div class="stat-card">
                    <span class="stat-label">Groq LLM</span>
                    <strong class="stat-value stat-value-sm">${llmStatus.configured ? "Configured" : "Key Missing"}</strong>
                    <span class="stat-hint">${escapeHtml(llmStatus.model)}</span>
                </div>
            </section>

            <!-- Quick Actions -->
            <section class="card">
                <div class="card-header" style="margin-bottom:0.75rem;">
                    <div>
                        <h2 class="card-title">Quick Actions</h2>
                        <p class="card-subtitle">Jump directly into uploading, chatting, or searching your knowledge base.</p>
                    </div>
                </div>
                <div class="toolbar-group">
                    <button id="qa-upload-btn" type="button" class="btn btn-primary">Upload Documents</button>
                    <button id="qa-chat-btn" type="button" class="btn btn-secondary">Start AI Chat</button>
                    <button id="qa-search-btn" type="button" class="btn btn-secondary">Semantic Search</button>
                    <button id="qa-indexing-btn" type="button" class="btn btn-ghost">Manage Indexing</button>
                </div>
            </section>

            <div class="grid-2">
                <!-- Recent Uploaded Documents -->
                <section class="card">
                    <div class="card-header">
                        <div>
                            <h2 class="card-title">Recent Documents</h2>
                            <p class="card-subtitle">Latest files uploaded to the library</p>
                        </div>
                        <button type="button" class="btn btn-ghost btn-sm" data-nav-go="documents">View All</button>
                    </div>
                    ${
                        recentDocs.length === 0
                            ? `<div class="empty-state">
                                <p class="empty-state-title">No documents uploaded yet</p>
                                <p class="empty-state-desc">Upload PDF, DOCX, TXT, CSV, or XLSX files to begin.</p>
                               </div>`
                            : `<ul class="simple-list">
                                ${recentDocs
                                    .map(
                                        (doc) => `
                                    <li class="simple-list-item clickable" data-open-doc="${escapeHtml(doc.document_id)}">
                                        <div>
                                            <div class="item-title">${escapeHtml(doc.document_name)}</div>
                                            <div class="item-meta">${escapeHtml(doc.file_type.toUpperCase())} · ${escapeHtml(formatBytes(doc.file_size_bytes))} · ${formatNumber(doc.chunk_count)} chunks</div>
                                        </div>
                                        <div class="toolbar-group">
                                            ${getProcessBadge(doc.status)}
                                            ${getIndexBadge(doc.indexing_status)}
                                        </div>
                                    </li>`
                                    )
                                    .join("")}
                               </ul>`
                    }
                </section>

                <!-- Recent Conversations -->
                <section class="card">
                    <div class="card-header">
                        <div>
                            <h2 class="card-title">Recent Conversations</h2>
                            <p class="card-subtitle">Grounded Q&amp;A threads saved locally</p>
                        </div>
                        <button type="button" class="btn btn-ghost btn-sm" data-nav-go="history">View All</button>
                    </div>
                    ${
                        recentConvs.length === 0
                            ? `<div class="empty-state">
                                <p class="empty-state-title">No conversations yet</p>
                                <p class="empty-state-desc">Start an AI chat to ask questions across your indexed documents.</p>
                               </div>`
                            : `<ul class="simple-list">
                                ${recentConvs
                                    .map(
                                        (conv) => `
                                    <li class="simple-list-item clickable" data-open-conv="${escapeHtml(conv.conversation_id)}">
                                        <div style="min-width:0;">
                                            <div class="item-title">${escapeHtml(conv.title)}</div>
                                            <div class="item-meta">${formatNumber(conv.message_count)} messages · Updated ${escapeHtml(formatDateTime(conv.updated_at))}</div>
                                        </div>
                                        <span class="badge">Open</span>
                                    </li>`
                                    )
                                    .join("")}
                               </ul>`
                    }
                </section>
            </div>

            <!-- Recent Indexing Activity -->
            <section class="card">
                <div class="card-header">
                    <div>
                        <h2 class="card-title">Recent Indexing Activity</h2>
                        <p class="card-subtitle">ChromaDB vector indexing history and error diagnostics</p>
                    </div>
                    <button type="button" class="btn btn-ghost btn-sm" data-nav-go="indexing">Indexing Console</button>
                </div>
                ${
                    indexingActivity.length === 0
                        ? `<div class="empty-state">
                            <p class="empty-state-title">No indexing activity recorded</p>
                            <p class="empty-state-desc">Index uploaded documents to populate the ChromaDB vector store.</p>
                           </div>`
                        : `<ul class="simple-list">
                            ${indexingActivity
                                .map(
                                    (doc) => `
                                <li class="simple-list-item clickable" data-open-doc="${escapeHtml(doc.document_id)}">
                                    <div>
                                        <div class="item-title">${escapeHtml(doc.document_name)}</div>
                                        <div class="item-meta">
                                            ${
                                                doc.indexing_error
                                                    ? escapeHtml(doc.indexing_error)
                                                    : `${formatNumber(doc.indexed_chunk_count)} vectors stored · ${escapeHtml(formatDateTime(doc.indexed_at))}`
                                            }
                                        </div>
                                    </div>
                                    ${getIndexBadge(doc.indexing_status)}
                                </li>`
                                )
                                .join("")}
                           </ul>`
                }
            </section>
        `;

        container.querySelector("#qa-upload-btn")?.addEventListener("click", () => ctx.navigate("documents"));
        container.querySelector("#qa-chat-btn")?.addEventListener("click", () => ctx.navigate("chat"));
        container.querySelector("#qa-search-btn")?.addEventListener("click", () => ctx.navigate("search"));
        container.querySelector("#qa-indexing-btn")?.addEventListener("click", () => ctx.navigate("indexing"));

        container.querySelectorAll("[data-nav-go]").forEach((btn) => {
            btn.addEventListener("click", () => ctx.navigate(btn.getAttribute("data-nav-go")));
        });
        container.querySelectorAll("[data-open-doc]").forEach((el) => {
            el.addEventListener("click", () =>
                ctx.navigate(`documents/${el.getAttribute("data-open-doc")}`)
            );
        });
        container.querySelectorAll("[data-open-conv]").forEach((el) => {
            el.addEventListener("click", () => {
                ctx.state.activeConversationId = el.getAttribute("data-open-conv");
                ctx.navigate("chat");
            });
        });
    } catch (err) {
        container.innerHTML = `<div class="alert alert-error">${escapeHtml(err.message)}</div>`;
    }
}
