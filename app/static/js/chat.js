/**
 * Dedicated 3-Pane AI Chat Page — RAG Q&A with Groq, citations, and conversation memory.
 */

import { api } from "./api.js";
import {
    debounce,
    escapeHtml,
    formatShortTime,
    renderSafeMarkdown,
    showConfirmDialog,
    showToast,
} from "./utils.js";

export async function renderChatPage(container, ctx) {
    let conversations = [];
    let indexedDocs = [];
    let isSubmitting = false;
    let selectedDocIds = new Set();
    let useAllDocs = true;
    let llmStatus = { configured: false, model: "unknown" };
    let settingsData = { rag_top_k: 5, rag_similarity_threshold: 0.85 };

    container.innerHTML = `
        <div class="chat-workspace">
            <!-- Left: Conversations Sidebar -->
            <section class="chat-pane chat-conversations-pane" aria-label="Chat conversations">
                <div class="chat-pane-header">
                    <strong class="card-title" style="font-size:0.92rem;">Conversations</strong>
                    <button id="chat-new-btn" type="button" class="btn btn-primary btn-sm">+ New</button>
                </div>
                <div style="padding:0.65rem 0.85rem 0;">
                    <input
                        id="chat-conv-search"
                        type="search"
                        class="form-input"
                        placeholder="Search conversations..."
                        aria-label="Search conversations"
                    />
                </div>
                <div id="chat-conv-list" class="chat-pane-body"></div>
            </section>

            <!-- Center: Active Chat Thread -->
            <section class="chat-pane chat-main-pane" aria-label="AI conversation">
                <div class="chat-pane-header">
                    <div style="min-width:0;">
                        <h2 id="chat-active-title" class="card-title" style="font-size:0.95rem;">New Conversation</h2>
                        <p id="chat-active-sub" class="card-subtitle" style="margin-top:0;">Grounded in indexed documents</p>
                    </div>
                    <div class="toolbar-group">
                        <button id="chat-clear-btn" type="button" class="btn btn-ghost btn-sm">Clear</button>
                    </div>
                </div>

                <div id="chat-readiness-box" class="alert alert-warning hidden" style="margin:0.75rem 1rem 0;"></div>

                <div id="chat-thread" class="chat-thread" aria-live="polite"></div>

                <div id="chat-error-box" class="alert alert-error hidden" style="margin:0 1rem 0.5rem;"></div>

                <form id="chat-composer-form" class="chat-composer-bar">
                    <textarea
                        id="chat-question-input"
                        class="form-textarea chat-textarea"
                        rows="2"
                        placeholder="Ask a question about your documents... (Enter to send, Shift+Enter for newline)"
                        aria-label="Ask a question"
                    ></textarea>
                    <button id="chat-send-btn" type="submit" class="btn btn-primary" disabled>
                        Send
                    </button>
                </form>
            </section>

            <!-- Right: Document Scope & Retrieval Info -->
            <aside class="chat-pane chat-context-pane" aria-label="Retrieval scope and settings">
                <div class="chat-pane-header">
                    <strong class="card-title" style="font-size:0.92rem;">Retrieval Scope</strong>
                    <span id="chat-scope-count" class="badge">All</span>
                </div>
                <div class="chat-pane-body">
                    <label class="doc-filter-item">
                        <input id="chat-all-docs-cb" type="checkbox" checked />
                        <span><strong>All Indexed Documents</strong></span>
                    </label>

                    <div id="chat-doc-filter-list" class="simple-list"></div>

                    <div style="margin-top:auto;padding-top:0.75rem;border-top:1px solid var(--border-subtle);">
                        <div class="stat-label" style="margin-bottom:0.4rem;">Retrieval Info</div>
                        <div id="chat-retrieval-info" class="item-meta"></div>
                    </div>
                </div>
            </aside>
        </div>
    `;

    const convSearchInput = container.querySelector("#chat-conv-search");
    const convListEl = container.querySelector("#chat-conv-list");
    const newBtn = container.querySelector("#chat-new-btn");
    const clearBtn = container.querySelector("#chat-clear-btn");
    const activeTitleEl = container.querySelector("#chat-active-title");
    const activeSubEl = container.querySelector("#chat-active-sub");
    const readinessBox = container.querySelector("#chat-readiness-box");
    const threadEl = container.querySelector("#chat-thread");
    const errorBox = container.querySelector("#chat-error-box");
    const formEl = container.querySelector("#chat-composer-form");
    const inputEl = container.querySelector("#chat-question-input");
    const sendBtn = container.querySelector("#chat-send-btn");
    const allDocsCb = container.querySelector("#chat-all-docs-cb");
    const docFilterListEl = container.querySelector("#chat-doc-filter-list");
    const scopeCountEl = container.querySelector("#chat-scope-count");
    const retrievalInfoEl = container.querySelector("#chat-retrieval-info");

    function updateSendButtonState() {
        sendBtn.disabled = isSubmitting || !inputEl.value.trim();
    }

    function scrollThreadBottom() {
        threadEl.scrollTop = threadEl.scrollHeight;
    }

    function showError(msg) {
        errorBox.textContent = msg;
        errorBox.classList.remove("hidden");
    }

    function clearError() {
        errorBox.classList.add("hidden");
        errorBox.textContent = "";
    }

    function renderReadiness() {
        const warnings = [];
        if (indexedDocs.length === 0) {
            warnings.push("No documents are currently indexed. Upload and index documents before asking questions.");
        }
        if (!llmStatus.configured) {
            warnings.push("Groq API key is not configured in .env. AI generation is unavailable until GROQ_API_KEY is set.");
        }
        if (warnings.length > 0) {
            readinessBox.textContent = warnings.join(" ");
            readinessBox.classList.remove("hidden");
        } else {
            readinessBox.classList.add("hidden");
        }
    }

    function formatCitationLabel(src) {
        const parts = [src.document_name];
        if (src.page_number != null) parts.push(`Page ${src.page_number}`);
        if (src.sheet_name) parts.push(`Sheet: ${src.sheet_name}`);
        parts.push(`Chunk ${src.chunk_index}`);
        return parts.join(" · ");
    }

    function renderMessages(messages, title = "New Conversation") {
        activeTitleEl.textContent = title;
        activeSubEl.textContent = `${messages.length} message(s) · Model: ${llmStatus.model || "Groq"}`;

        if (!messages || messages.length === 0) {
            threadEl.innerHTML = `
                <div class="chat-empty-state">
                    <p class="empty-state-title">Ask anything about your documents</p>
                    <p class="empty-state-desc">
                        DocuMind AI retrieves the most relevant chunks from ChromaDB and cites exact document sources.
                    </p>
                </div>
            `;
            return;
        }

        threadEl.innerHTML = messages
            .map((m) => {
                const isUser = m.role === "user";
                const noAnsClass = m.status === "no_answer" ? "no-answer" : "";
                const time = formatShortTime(m.created_at);
                const label = isUser ? "You" : `DocuMind AI${m.model ? ` · ${m.model}` : ""}`;
                const bodyHtml = isUser ? escapeHtml(m.content) : renderSafeMarkdown(m.content);

                const citationsHtml =
                    !isUser && Array.isArray(m.sources) && m.sources.length > 0
                        ? `<div class="citations-box">
                            <span class="citations-label">Sources (${m.sources.length})</span>
                            <div class="citations-list">
                                ${m.sources
                                    .map(
                                        (s) => `
                                    <button type="button" class="citation-chip" data-cite-doc="${escapeHtml(s.document_id)}" title="Open document details">
                                        <span>${escapeHtml(formatCitationLabel(s))}</span>
                                    </button>`
                                    )
                                    .join("")}
                            </div>
                           </div>`
                        : "";

                return `
                    <div class="msg-group ${isUser ? "user" : "assistant"} ${noAnsClass}">
                        <div class="msg-meta">
                            <span>${escapeHtml(label)}</span>
                            ${time ? `<span>· ${escapeHtml(time)}</span>` : ""}
                        </div>
                        <div class="msg-bubble">${bodyHtml}</div>
                        ${citationsHtml}
                    </div>
                `;
            })
            .join("");
        scrollThreadBottom();
    }

    function appendMessageBubble(role, content, extra = {}) {
        const empty = threadEl.querySelector(".chat-empty-state");
        if (empty) threadEl.innerHTML = "";

        const group = document.createElement("div");
        const noAnsClass = extra.status === "no_answer" ? "no-answer" : "";
        group.className = `msg-group ${role} ${noAnsClass}`.trim();

        const time = new Date().toLocaleTimeString([], { hour: "2-digit", minute: "2-digit" });
        const label = role === "user" ? "You" : `DocuMind AI${extra.model ? ` · ${extra.model}` : ""}`;
        const bodyHtml = role === "user" ? escapeHtml(content) : renderSafeMarkdown(content);

        const citationsHtml =
            role === "assistant" && Array.isArray(extra.sources) && extra.sources.length > 0
                ? `<div class="citations-box">
                    <span class="citations-label">Sources (${extra.sources.length})</span>
                    <div class="citations-list">
                        ${extra.sources
                            .map(
                                (s) => `
                            <button type="button" class="citation-chip" data-cite-doc="${escapeHtml(s.document_id)}" title="Open document details">
                                <span>${escapeHtml(formatCitationLabel(s))}</span>
                            </button>`
                            )
                            .join("")}
                    </div>
                   </div>`
                : "";

        const v = extra.verification;
        const metaBadges =
            role === "assistant"
                ? `<div class="badge-row" style="margin-top:0.4rem;">
                    ${extra.retrieval_mode ? `<span class="badge">${escapeHtml(String(extra.retrieval_mode).toUpperCase())}</span>` : ""}
                    ${extra.reranked ? `<span class="badge info">Reranked</span>` : ""}
                    ${
                        v
                            ? `<span class="badge ${v.verified && !v.insufficient_evidence ? "ok" : "warn"}" title="${escapeHtml(v.note || "")}">
                                ${v.verified && !v.insufficient_evidence ? "Citations Verified" : "Limited Evidence"}
                               </span>`
                            : ""
                    }
                    ${
                        extra.rewritten_query && extra.rewritten_query !== extra.original_question
                            ? `<span class="badge" title="Resolved standalone search query">Resolved: ${escapeHtml(extra.rewritten_query)}</span>`
                            : ""
                    }
                   </div>`
                : "";

        group.innerHTML = `
            <div class="msg-meta">
                <span>${escapeHtml(label)}</span>
                <span>· ${escapeHtml(time)}</span>
            </div>
            <div class="msg-bubble">${bodyHtml}</div>
            ${metaBadges}
            ${citationsHtml}
        `;
        threadEl.appendChild(group);
        scrollThreadBottom();
    }

    function renderConversationsList() {
        const q = convSearchInput.value.trim().toLowerCase();
        const filtered = conversations.filter((c) =>
            !q || c.title.toLowerCase().includes(q) || (c.last_message_preview || "").toLowerCase().includes(q)
        );

        if (filtered.length === 0) {
            convListEl.innerHTML = `<div class="empty-state" style="padding:1rem;"><p class="empty-state-desc">No conversations found.</p></div>`;
            return;
        }

        convListEl.innerHTML = filtered
            .map((c) => {
                const isActive = c.conversation_id === ctx.state.activeConversationId;
                return `
                    <div class="conv-item ${isActive ? "active" : ""}" data-conv-id="${escapeHtml(c.conversation_id)}">
                        <span class="conv-title" title="${escapeHtml(c.title)}">${escapeHtml(c.title)}</span>
                        <button
                            type="button"
                            class="btn btn-ghost btn-sm"
                            style="padding:0.15rem 0.35rem;"
                            data-del-conv="${escapeHtml(c.conversation_id)}"
                            data-del-title="${escapeHtml(c.title)}"
                            aria-label="Delete conversation"
                        >✕</button>
                    </div>
                `;
            })
            .join("");
    }

    function renderDocumentScope() {
        if (indexedDocs.length === 0) {
            docFilterListEl.innerHTML = `<p class="item-meta">No indexed documents available.</p>`;
        } else {
            docFilterListEl.innerHTML = indexedDocs
                .map((d) => {
                    const checked = !useAllDocs && selectedDocIds.has(d.document_id) ? "checked" : "";
                    return `
                        <label class="doc-filter-item">
                            <input type="checkbox" value="${escapeHtml(d.document_id)}" ${checked} />
                            <span style="overflow:hidden;text-overflow:ellipsis;white-space:nowrap;" title="${escapeHtml(d.document_name)}">
                                ${escapeHtml(d.document_name)}
                            </span>
                        </label>
                    `;
                })
                .join("");
        }

        allDocsCb.checked = useAllDocs;
        scopeCountEl.textContent = useAllDocs ? `All (${indexedDocs.length})` : `${selectedDocIds.size} Selected`;
        retrievalInfoEl.innerHTML = `
            <div>Model: <strong>${escapeHtml(llmStatus.model)}</strong></div>
            <div>Top-K Chunks: <strong>${settingsData.rag_top_k}</strong></div>
            <div>Cosine Cutoff: <strong>${settingsData.rag_similarity_threshold}</strong></div>
            <div>Indexed Docs: <strong>${indexedDocs.length}</strong></div>
        `;
    }

    async function loadInitialData() {
        try {
            const [docsRes, convsRes, llmRes, cfgRes] = await Promise.all([
                api.listDocuments(),
                api.listConversations(),
                api.getLLMStatus(),
                api.getSettings(),
            ]);

            indexedDocs = (docsRes.documents || []).filter(
                (d) => d.status === "processed" && d.indexing_status === "indexed"
            );
            conversations = convsRes.conversations || [];
            llmStatus = llmRes;
            settingsData = cfgRes;

            renderReadiness();
            renderDocumentScope();
            renderConversationsList();

            if (ctx.state.activeConversationId) {
                const exists = conversations.some(
                    (c) => c.conversation_id === ctx.state.activeConversationId
                );
                if (exists) {
                    await openConversation(ctx.state.activeConversationId);
                    return;
                }
                ctx.state.activeConversationId = null;
            }
            renderMessages([], "New Conversation");
        } catch (err) {
            showError(err.message);
        }
    }

    async function openConversation(convId) {
        clearError();
        try {
            const hist = await api.getConversationHistory(convId);
            ctx.state.activeConversationId = hist.conversation_id;
            renderConversationsList();
            renderMessages(hist.messages || [], hist.title);
        } catch (err) {
            showError(err.message);
        }
    }

    async function handleNewChat() {
        clearError();
        try {
            const created = await api.createConversation();
            ctx.state.activeConversationId = created.conversation_id;
            const convsRes = await api.listConversations();
            conversations = convsRes.conversations || [];
            renderConversationsList();
            renderMessages([], created.title);
            inputEl.focus();
        } catch (err) {
            showError(err.message);
        }
    }

    async function handleSubmit(e) {
        if (e) e.preventDefault();
        if (isSubmitting) return;
        const question = inputEl.value.trim();
        if (!question) return;

        clearError();
        isSubmitting = true;
        inputEl.value = "";
        updateSendButtonState();
        sendBtn.textContent = "Thinking...";

        appendMessageBubble("user", question);
        const loadingEl = document.createElement("div");
        loadingEl.className = "msg-group assistant";
        loadingEl.innerHTML = `
            <div class="msg-bubble" style="display:flex;align-items:center;gap:0.55rem;">
                <span class="spinner"></span>
                <span>Searching ChromaDB &amp; generating grounded answer...</span>
            </div>
        `;
        threadEl.appendChild(loadingEl);
        scrollThreadBottom();

        try {
            const docIds = !useAllDocs && selectedDocIds.size > 0 ? Array.from(selectedDocIds) : null;
            const res = await api.sendChat({
                question,
                conversation_id: ctx.state.activeConversationId,
                document_ids: docIds,
            });
            loadingEl.remove();

            ctx.state.activeConversationId = res.conversation_id;
            appendMessageBubble("assistant", res.answer, {
                status: res.status,
                model: res.model,
                sources: res.sources || [],
                retrieval_mode: res.retrieval_mode,
                reranked: res.reranked,
                verification: res.verification,
                rewritten_query: res.rewritten_query,
                original_question: question,
            });

            const convsRes = await api.listConversations();
            conversations = convsRes.conversations || [];
            const activeConv = conversations.find((c) => c.conversation_id === res.conversation_id);
            if (activeConv) activeTitleEl.textContent = activeConv.title;
            renderConversationsList();
        } catch (err) {
            loadingEl.remove();
            showError(err.message);
            showToast(err.message, "error");
        } finally {
            isSubmitting = false;
            sendBtn.textContent = "Send";
            updateSendButtonState();
            inputEl.focus();
        }
    }

    // Event bindings
    inputEl.addEventListener("input", updateSendButtonState);
    inputEl.addEventListener("keydown", (e) => {
        if (e.key === "Enter" && !e.shiftKey) {
            e.preventDefault();
            if (!sendBtn.disabled) handleSubmit();
        }
    });
    formEl.addEventListener("submit", handleSubmit);
    newBtn.addEventListener("click", handleNewChat);

    clearBtn.addEventListener("click", async () => {
        if (!ctx.state.activeConversationId) {
            renderMessages([], "New Conversation");
            return;
        }
        const confirmed = await showConfirmDialog({
            title: "Clear Conversation",
            message: "Remove all messages in this conversation while keeping the conversation thread?",
            confirmLabel: "Clear Messages",
            dangerous: true,
        });
        if (!confirmed) return;

        try {
            await api.clearConversation(ctx.state.activeConversationId);
            const convsRes = await api.listConversations();
            conversations = convsRes.conversations || [];
            renderConversationsList();
            renderMessages([], "New Conversation");
            showToast("Conversation cleared.", "success");
        } catch (err) {
            showToast(err.message, "error");
        }
    });

    convSearchInput.addEventListener("input", debounce(renderConversationsList, 180));

    convListEl.addEventListener("click", async (e) => {
        const delBtn = e.target.closest("[data-del-conv]");
        if (delBtn) {
            e.stopPropagation();
            const id = delBtn.getAttribute("data-del-conv");
            const title = delBtn.getAttribute("data-del-title") || "conversation";
            const confirmed = await showConfirmDialog({
                title: "Delete Conversation",
                message: `Delete '${title}' and all of its messages permanently?`,
                confirmLabel: "Delete",
                dangerous: true,
            });
            if (!confirmed) return;
            try {
                await api.deleteConversation(id);
                if (ctx.state.activeConversationId === id) {
                    ctx.state.activeConversationId = null;
                    renderMessages([], "New Conversation");
                }
                const convsRes = await api.listConversations();
                conversations = convsRes.conversations || [];
                renderConversationsList();
                showToast("Conversation deleted.", "success");
            } catch (err) {
                showToast(err.message, "error");
            }
            return;
        }

        const item = e.target.closest("[data-conv-id]");
        if (item) {
            await openConversation(item.getAttribute("data-conv-id"));
        }
    });

    threadEl.addEventListener("click", (e) => {
        const citeBtn = e.target.closest("[data-cite-doc]");
        if (citeBtn) {
            ctx.navigate(`documents/${citeBtn.getAttribute("data-cite-doc")}`);
        }
    });

    allDocsCb.addEventListener("change", () => {
        if (allDocsCb.checked) {
            useAllDocs = true;
            selectedDocIds.clear();
        } else if (indexedDocs.length > 0 && selectedDocIds.size === 0) {
            useAllDocs = false;
            selectedDocIds.add(indexedDocs[0].document_id);
        }
        renderDocumentScope();
    });

    docFilterListEl.addEventListener("change", (e) => {
        const cb = e.target;
        if (cb.type !== "checkbox") return;
        if (cb.checked) {
            selectedDocIds.add(cb.value);
            useAllDocs = false;
        } else {
            selectedDocIds.delete(cb.value);
            if (selectedDocIds.size === 0) useAllDocs = true;
        }
        renderDocumentScope();
    });

    await loadInitialData();
    updateSendButtonState();
}
