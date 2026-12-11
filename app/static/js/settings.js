/**
 * Application Settings Page — Safe public configuration view & runtime RAG tuning.
 */

import { api } from "./api.js";
import { escapeHtml, formatBytes, formatDateTime, showConfirmDialog, showToast } from "./utils.js";

export async function renderSettingsPage(container, ctx) {
    container.innerHTML = `
        <div class="card">
            <div class="empty-state">
                <span class="spinner"></span>
                <p class="empty-state-desc" style="margin-top:0.6rem;">Loading configuration...</p>
            </div>
        </div>
    `;

    try {
        const cfg = await api.getSettings();

        container.innerHTML = `
            <div class="grid-2">
                <!-- Read-Only System & Model Metadata -->
                <section class="card">
                    <div class="card-header">
                        <div>
                            <h2 class="card-title">System &amp; Ingestion Configuration</h2>
                            <p class="card-subtitle">Active server configuration (API keys and server paths are never exposed).</p>
                        </div>
                    </div>

                    <ul class="simple-list">
                        <li class="simple-list-item">
                            <span class="item-meta">Application</span>
                            <strong>${escapeHtml(cfg.app_name)} (v${escapeHtml(cfg.version)} · ${escapeHtml(cfg.app_env)})</strong>
                        </li>
                        <li class="simple-list-item">
                            <span class="item-meta">Supported Formats</span>
                            <strong>${escapeHtml(cfg.supported_formats.join(", "))}</strong>
                        </li>
                        <li class="simple-list-item">
                            <span class="item-meta">Maximum Upload Size</span>
                            <strong>${cfg.max_upload_size_mb} MB</strong>
                        </li>
                        <li class="simple-list-item">
                            <span class="item-meta">Chunk Size / Overlap</span>
                            <strong>${cfg.chunk_size} / ${cfg.chunk_overlap} chars</strong>
                        </li>
                        <li class="simple-list-item">
                            <span class="item-meta">Embedding Model</span>
                            <strong>${escapeHtml(cfg.embedding_model_name)}</strong>
                        </li>
                        <li class="simple-list-item">
                            <span class="item-meta">Embedding Dimensions &amp; Device</span>
                            <strong>${cfg.embedding_dimension}-D · ${escapeHtml(cfg.embedding_device.toUpperCase())} (batch ${cfg.embedding_batch_size})</strong>
                        </li>
                        <li class="simple-list-item">
                            <span class="item-meta">Vector Database</span>
                            <strong>ChromaDB (${escapeHtml(cfg.chroma_collection_name)}) · ${escapeHtml(cfg.vector_store_status)}</strong>
                        </li>
                        <li class="simple-list-item">
                            <span class="item-meta">Groq LLM Configuration</span>
                            <strong>${escapeHtml(cfg.groq_model)} · ${cfg.groq_configured ? "Key Configured" : "Key Missing"}</strong>
                        </li>
                        <li class="simple-list-item">
                            <span class="item-meta">Hybrid Search &amp; Reranker</span>
                            <strong>${cfg.hybrid_search_enabled ? "Hybrid (Dense + BM25)" : "Dense Only"} · ${escapeHtml(cfg.reranker_model_name)}</strong>
                        </li>
                        <li class="simple-list-item">
                            <span class="item-meta">Authentication &amp; Local OCR</span>
                            <strong>Auth: ${cfg.auth_enabled ? "Enabled" : "Disabled"} · OCR: ${cfg.ocr_enabled ? "Enabled" : "Disabled"}</strong>
                        </li>
                    </ul>
                </section>

                <!-- Safe Runtime Tuning -->
                <section class="card">
                    <div class="card-header">
                        <div>
                            <h2 class="card-title">Runtime RAG &amp; LLM Tuning</h2>
                            <p class="card-subtitle">Safely adjust retrieval and generation parameters for the active server session.</p>
                        </div>
                    </div>

                    <form id="settings-tune-form" class="settings-grid">
                        <div class="form-field">
                            <label for="set-rag-topk" class="form-label">Default Retrieval Top-K (1–50)</label>
                            <input id="set-rag-topk" type="number" min="1" max="50" class="form-input" value="${cfg.rag_top_k}" required />
                        </div>

                        <div class="form-field">
                            <label for="set-sim-thresh" class="form-label">Max Cosine Distance Cutoff (0.0–2.0)</label>
                            <input id="set-sim-thresh" type="number" min="0" max="2" step="0.05" class="form-input" value="${cfg.rag_similarity_threshold}" required />
                        </div>

                        <div class="form-field">
                            <label for="set-max-ctx" class="form-label">Max Context Budget (chars)</label>
                            <input id="set-max-ctx" type="number" min="500" max="50000" step="100" class="form-input" value="${cfg.max_context_chars}" required />
                        </div>

                        <div class="form-field">
                            <label for="set-hist-limit" class="form-label">Chat Memory Window (messages)</label>
                            <input id="set-hist-limit" type="number" min="0" max="50" class="form-input" value="${cfg.chat_history_limit}" required />
                        </div>

                        <div class="form-field">
                            <label for="set-temp" class="form-label">Groq Temperature (0.0–2.0)</label>
                            <input id="set-temp" type="number" min="0" max="2" step="0.05" class="form-input" value="${cfg.groq_temperature}" required />
                        </div>

                        <div class="form-field">
                            <label for="set-max-tokens" class="form-label">Groq Max Output Tokens (64–8192)</label>
                            <input id="set-max-tokens" type="number" min="64" max="8192" step="64" class="form-input" value="${cfg.groq_max_tokens}" required />
                        </div>

                        <div style="grid-column:1 / -1;display:flex;flex-wrap:wrap;gap:1rem;padding-top:0.25rem;">
                            <label class="checkbox-inline">
                                <input id="set-hybrid-enabled" type="checkbox" ${cfg.hybrid_search_enabled ? "checked" : ""} />
                                <span>Enable Hybrid Search (Dense + BM25)</span>
                            </label>
                            <label class="checkbox-inline">
                                <input id="set-reranker-enabled" type="checkbox" ${cfg.reranker_enabled ? "checked" : ""} />
                                <span>Enable Cross-Encoder Reranking</span>
                            </label>
                            <label class="checkbox-inline">
                                <input id="set-ocr-enabled" type="checkbox" ${cfg.ocr_enabled ? "checked" : ""} />
                                <span>Enable Local Scanned PDF OCR</span>
                            </label>
                        </div>

                        <div style="grid-column:1 / -1;display:flex;justify-content:flex-end;gap:0.6rem;margin-top:0.35rem;">
                            <button id="settings-save-btn" type="submit" class="btn btn-primary">Save Runtime Settings</button>
                        </div>
                    </form>

                    <div class="alert alert-info" style="margin-top:1rem;">
                        <strong>Security Note:</strong> Secret credentials (such as <code>GROQ_API_KEY</code> and <code>AUTH_SECRET_KEY</code>) stay exclusively on the server via <code>.env</code>. Uploaded documents, vector chunks, and conversation histories are isolated per authenticated user.
                    </div>
                </section>
            </div>

            <!-- Phase 5: Backup & Restore and RAG Evaluation -->
            <div class="grid-2" style="margin-top:1.1rem;">
                <section class="card">
                    <div class="card-header">
                        <div>
                            <h2 class="card-title">Backup &amp; Restore</h2>
                            <p class="card-subtitle">Snapshot uploads, SQLite databases, and ChromaDB persistent vectors.</p>
                        </div>
                        <button id="backup-create-btn" type="button" class="btn btn-secondary btn-sm">Create Backup</button>
                    </div>
                    <div id="backup-list-wrap">
                        <div class="empty-state" style="padding:1rem;"><span class="spinner"></span></div>
                    </div>
                </section>

                <section class="card">
                    <div class="card-header">
                        <div>
                            <h2 class="card-title">RAG Evaluation Suite</h2>
                            <p class="card-subtitle">Run reproducible retrieval &amp; citation benchmarks across all 5 file formats.</p>
                        </div>
                        <button id="eval-run-btn" type="button" class="btn btn-primary btn-sm">Run Evaluation</button>
                    </div>
                    <div id="eval-results-wrap">
                        <p class="card-subtitle">Click <strong>Run Evaluation</strong> to compute Precision@K, Recall@K, MRR, Hit Rate@K, nDCG@K, and citation verification metrics in an isolated temporary workspace.</p>
                    </div>
                </section>
            </div>
        `;

        const form = container.querySelector("#settings-tune-form");
        const saveBtn = container.querySelector("#settings-save-btn");

        form.addEventListener("submit", async (e) => {
            e.preventDefault();
            saveBtn.disabled = true;
            saveBtn.textContent = "Saving...";

            try {
                await api.updateSettings({
                    rag_top_k: Number(container.querySelector("#set-rag-topk").value),
                    rag_similarity_threshold: Number(container.querySelector("#set-sim-thresh").value),
                    max_context_chars: Number(container.querySelector("#set-max-ctx").value),
                    chat_history_limit: Number(container.querySelector("#set-hist-limit").value),
                    groq_temperature: Number(container.querySelector("#set-temp").value),
                    groq_max_tokens: Number(container.querySelector("#set-max-tokens").value),
                    hybrid_search_enabled: Boolean(container.querySelector("#set-hybrid-enabled").checked),
                    reranker_enabled: Boolean(container.querySelector("#set-reranker-enabled").checked),
                    ocr_enabled: Boolean(container.querySelector("#set-ocr-enabled").checked),
                });
                showToast("Runtime RAG settings updated.", "success");
                ctx.refreshTopbar();
            } catch (err) {
                showToast(err.message, "error");
            } finally {
                saveBtn.disabled = false;
                saveBtn.textContent = "Save Runtime Settings";
            }
        });

        const backupListWrap = container.querySelector("#backup-list-wrap");
        const backupCreateBtn = container.querySelector("#backup-create-btn");

        async function loadBackups() {
            try {
                const res = await api.listBackups();
                const items = res.backups || [];
                if (items.length === 0) {
                    backupListWrap.innerHTML = `<div class="empty-state" style="padding:1rem;"><p class="empty-state-desc">No backups created yet.</p></div>`;
                    return;
                }
                backupListWrap.innerHTML = `
                    <ul class="simple-list">
                        ${items
                            .slice(0, 8)
                            .map(
                                (b) => `
                            <li class="simple-list-item">
                                <div>
                                    <div class="item-title">${escapeHtml(b.backup_name)}</div>
                                    <div class="item-meta">${escapeHtml(formatBytes(b.size_bytes))} · ${escapeHtml(formatDateTime(b.created_at))}</div>
                                </div>
                                <button type="button" class="btn btn-secondary btn-sm" data-restore-backup="${escapeHtml(b.backup_name)}">Restore</button>
                            </li>`
                            )
                            .join("")}
                    </ul>
                `;
            } catch (err) {
                backupListWrap.innerHTML = `<div class="alert alert-error">${escapeHtml(err.message)}</div>`;
            }
        }

        backupCreateBtn.addEventListener("click", async () => {
            backupCreateBtn.disabled = true;
            backupCreateBtn.textContent = "Creating...";
            try {
                const res = await api.createBackup();
                showToast(res.message || "Backup created.", "success");
                await loadBackups();
            } catch (err) {
                showToast(err.message, "error");
            } finally {
                backupCreateBtn.disabled = false;
                backupCreateBtn.textContent = "Create Backup";
            }
        });

        backupListWrap.addEventListener("click", async (e) => {
            const btn = e.target.closest("[data-restore-backup]");
            if (!btn) return;
            const backupName = btn.getAttribute("data-restore-backup");
            const ok = await showConfirmDialog({
                title: "Restore Backup",
                message: `Restore "${backupName}"? Current files will be overwritten with the archived snapshot.`,
                confirmLabel: "Restore Snapshot",
                dangerous: true,
            });
            if (!ok) return;

            btn.disabled = true;
            btn.textContent = "Restoring...";
            try {
                const res = await api.restoreBackup(backupName);
                showToast(res.message || "Backup restored.", "success");
                ctx.refreshTopbar();
            } catch (err) {
                showToast(err.message, "error");
            } finally {
                btn.disabled = false;
                btn.textContent = "Restore";
            }
        });

        loadBackups();

        const evalRunBtn = container.querySelector("#eval-run-btn");
        const evalResultsWrap = container.querySelector("#eval-results-wrap");

        evalRunBtn.addEventListener("click", async () => {
            evalRunBtn.disabled = true;
            evalRunBtn.textContent = "Running...";
            evalResultsWrap.innerHTML = `<div class="empty-state" style="padding:1rem;"><span class="spinner"></span><p class="empty-state-desc" style="margin-top:0.5rem;">Running evaluation dataset...</p></div>`;
            try {
                const rep = await api.runEvaluation();
                evalResultsWrap.innerHTML = `
                    <div class="badge-row" style="margin-bottom:0.65rem;">
                        <span class="badge">${escapeHtml(rep.dataset_name)} (${rep.dataset_size} cases)</span>
                        <span class="badge">${escapeHtml(rep.retrieval_mode.toUpperCase())}</span>
                        <span class="badge ${rep.reranked ? "info" : ""}">${rep.reranked ? "Reranked" : "Unreranked"}</span>
                    </div>
                    <div class="metric-mini-grid">
                        <div class="simple-list-item"><div><div class="item-meta">Precision@${rep.top_k}</div><div class="item-title">${rep.mean_precision_at_k.toFixed(3)}</div></div></div>
                        <div class="simple-list-item"><div><div class="item-meta">Recall@${rep.top_k}</div><div class="item-title">${rep.mean_recall_at_k.toFixed(3)}</div></div></div>
                        <div class="simple-list-item"><div><div class="item-meta">MRR</div><div class="item-title">${rep.mrr.toFixed(3)}</div></div></div>
                        <div class="simple-list-item"><div><div class="item-meta">nDCG@${rep.top_k}</div><div class="item-title">${rep.mean_ndcg_at_k.toFixed(3)}</div></div></div>
                        <div class="simple-list-item"><div><div class="item-meta">Citation Match</div><div class="item-title">${rep.mean_citation_correctness.toFixed(3)}</div></div></div>
                        <div class="simple-list-item"><div><div class="item-meta">Avg Retrieval</div><div class="item-title">${rep.avg_retrieval_latency_ms.toFixed(1)} ms</div></div></div>
                    </div>
                `;
                showToast("RAG evaluation completed.", "success");
            } catch (err) {
                evalResultsWrap.innerHTML = `<div class="alert alert-error">${escapeHtml(err.message)}</div>`;
                showToast(err.message, "error");
            } finally {
                evalRunBtn.disabled = false;
                evalRunBtn.textContent = "Run Evaluation";
            }
        });
    } catch (err) {
        container.innerHTML = `<div class="alert alert-error">${escapeHtml(err.message)}</div>`;
    }
}
