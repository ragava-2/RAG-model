/**
 * Conversation History Management Page — Search, Open, Rename, Create, Delete.
 */

import { api } from "./api.js";
import {
    debounce,
    escapeHtml,
    formatDateTime,
    formatNumber,
    showConfirmDialog,
    showPromptDialog,
    showToast,
} from "./utils.js";

export async function renderHistoryPage(container, ctx) {
    let conversations = [];

    container.innerHTML = `
        <section class="card">
            <div class="card-header">
                <div>
                    <h2 class="card-title">Conversation History</h2>
                    <p class="card-subtitle">Inspect, rename, resume, or delete saved RAG conversations.</p>
                </div>
                <div class="toolbar-group">
                    <button id="hist-new-btn" type="button" class="btn btn-primary btn-sm">+ New Conversation</button>
                    <button id="hist-refresh-btn" type="button" class="btn btn-secondary btn-sm">Refresh</button>
                </div>
            </div>

            <div class="toolbar">
                <input
                    id="hist-search-input"
                    type="search"
                    class="form-input filter-input"
                    placeholder="Search conversations by title or preview..."
                    aria-label="Search conversations"
                />
                <span id="hist-count-badge" class="badge">0 conversations</span>
            </div>

            <div id="hist-list-wrap">
                <div class="empty-state"><span class="spinner"></span></div>
            </div>
        </section>
    `;

    const searchInput = container.querySelector("#hist-search-input");
    const countBadge = container.querySelector("#hist-count-badge");
    const listWrap = container.querySelector("#hist-list-wrap");

    function renderList() {
        const q = searchInput.value.trim().toLowerCase();
        const filtered = conversations.filter(
            (c) =>
                !q ||
                c.title.toLowerCase().includes(q) ||
                (c.last_message_preview || "").toLowerCase().includes(q)
        );

        countBadge.textContent = `${filtered.length} conversation${filtered.length === 1 ? "" : "s"}`;

        if (conversations.length === 0) {
            listWrap.innerHTML = `
                <div class="empty-state">
                    <p class="empty-state-title">No saved conversations</p>
                    <p class="empty-state-desc">Create a new conversation or start asking questions in AI Chat.</p>
                </div>
            `;
            return;
        }

        if (filtered.length === 0) {
            listWrap.innerHTML = `
                <div class="empty-state">
                    <p class="empty-state-title">No conversations match "${escapeHtml(q)}"</p>
                </div>
            `;
            return;
        }

        listWrap.innerHTML = `
            <div class="table-wrap">
                <table class="data-table">
                    <thead>
                        <tr>
                            <th>Title &amp; Recent Preview</th>
                            <th>Messages</th>
                            <th>Created</th>
                            <th>Last Updated</th>
                            <th class="text-right">Actions</th>
                        </tr>
                    </thead>
                    <tbody>
                        ${filtered
                            .map(
                                (c) => `
                            <tr>
                                <td>
                                    <div class="item-title">${escapeHtml(c.title)}</div>
                                    <div class="item-meta">${escapeHtml(c.last_message_preview || "No messages yet")}</div>
                                </td>
                                <td><span class="badge">${formatNumber(c.message_count)}</span></td>
                                <td>${escapeHtml(formatDateTime(c.created_at))}</td>
                                <td>${escapeHtml(formatDateTime(c.updated_at))}</td>
                                <td class="text-right">
                                    <div class="row-actions">
                                        <button type="button" class="btn btn-primary btn-sm" data-open-conv="${escapeHtml(c.conversation_id)}">Open</button>
                                        <button type="button" class="btn btn-secondary btn-sm" data-rename-conv="${escapeHtml(c.conversation_id)}" data-current-title="${escapeHtml(c.title)}">Rename</button>
                                        <button type="button" class="btn btn-danger btn-sm" data-del-conv="${escapeHtml(c.conversation_id)}" data-conv-title="${escapeHtml(c.title)}">Delete</button>
                                    </div>
                                </td>
                            </tr>`
                            )
                            .join("")}
                    </tbody>
                </table>
            </div>
        `;
    }

    async function loadConversations() {
        try {
            const res = await api.listConversations();
            conversations = res.conversations || [];
            renderList();
        } catch (err) {
            listWrap.innerHTML = `<div class="alert alert-error">${escapeHtml(err.message)}</div>`;
        }
    }

    container.querySelector("#hist-new-btn").addEventListener("click", async () => {
        try {
            const created = await api.createConversation();
            ctx.state.activeConversationId = created.conversation_id;
            showToast("Created new conversation.", "success");
            ctx.navigate("chat");
        } catch (err) {
            showToast(err.message, "error");
        }
    });

    container.querySelector("#hist-refresh-btn").addEventListener("click", loadConversations);
    searchInput.addEventListener("input", debounce(renderList, 180));

    listWrap.addEventListener("click", async (e) => {
        const openBtn = e.target.closest("[data-open-conv]");
        if (openBtn) {
            ctx.state.activeConversationId = openBtn.getAttribute("data-open-conv");
            ctx.navigate("chat");
            return;
        }

        const renameBtn = e.target.closest("[data-rename-conv]");
        if (renameBtn) {
            const id = renameBtn.getAttribute("data-rename-conv");
            const currentTitle = renameBtn.getAttribute("data-current-title") || "";
            const newTitle = await showPromptDialog({
                title: "Rename Conversation",
                message: "Enter a new title for this conversation:",
                defaultValue: currentTitle,
                confirmLabel: "Save Title",
            });
            if (!newTitle || newTitle === currentTitle) return;

            try {
                await api.renameConversation(id, newTitle);
                showToast("Conversation renamed.", "success");
                await loadConversations();
            } catch (err) {
                showToast(err.message, "error");
            }
            return;
        }

        const delBtn = e.target.closest("[data-del-conv]");
        if (delBtn) {
            const id = delBtn.getAttribute("data-del-conv");
            const title = delBtn.getAttribute("data-conv-title") || "conversation";
            const confirmed = await showConfirmDialog({
                title: "Delete Conversation",
                message: `Delete '${title}' and all of its message history permanently?`,
                confirmLabel: "Delete",
                dangerous: true,
            });
            if (!confirmed) return;

            try {
                await api.deleteConversation(id);
                if (ctx.state.activeConversationId === id) {
                    ctx.state.activeConversationId = null;
                }
                showToast("Conversation deleted.", "success");
                await loadConversations();
            } catch (err) {
                showToast(err.message, "error");
            }
        }
    });

    await loadConversations();
}
