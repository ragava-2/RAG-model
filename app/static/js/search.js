/**
 * Dedicated Semantic Search Page — Vector similarity query interface across ChromaDB.
 */

import { api } from "./api.js";
import { escapeHtml, showToast } from "./utils.js";

export async function renderSearchPage(container, ctx) {
    let docs = [];
    try {
        const docsRes = await api.listDocuments();
        docs = (docsRes.documents || []).filter((d) => d.status === "processed");
    } catch {
        docs = [];
    }

    container.innerHTML = `
        <section class="card">
            <div class="card-header">
                <div>
                    <h2 class="card-title">Semantic Search</h2>
                    <p class="card-subtitle">
                        Search across indexed document chunks using 384-D Sentence Transformer embeddings and ChromaDB cosine distance.
                    </p>
                </div>
            </div>

            <div class="alert alert-info" style="margin-bottom:1rem;">
                <strong>Understanding Cosine Distance:</strong> ChromaDB reports cosine distance from <code>0.0</code> (identical meaning) to <code>2.0</code> (opposite). Lower distance indicates a closer semantic match — it is <em>not</em> a percentage or confidence score.
            </div>

            <form id="sem-search-form">
                <div class="toolbar" style="margin-bottom:0.85rem;">
                    <input
                        id="sem-query-input"
                        type="text"
                        class="form-input"
                        style="flex:1 1 320px;"
                        placeholder="Enter a natural-language question or topic..."
                        autocomplete="off"
                    />
                    <div class="toolbar-group">
                        <button id="sem-clear-btn" type="button" class="btn btn-ghost">Clear</button>
                        <button id="sem-submit-btn" type="submit" class="btn btn-primary">Search</button>
                    </div>
                </div>

                <div class="toolbar-group">
                    <div class="form-field" style="flex:1 1 220px;">
                        <label for="sem-doc-filter" class="form-label">Document Filter</label>
                        <select id="sem-doc-filter" class="form-select">
                            <option value="">All Indexed Documents</option>
                            ${docs
                                .map(
                                    (d) =>
                                        `<option value="${escapeHtml(d.document_id)}">${escapeHtml(d.document_name)} (${d.indexing_status === "indexed" ? "indexed" : "pending"})</option>`
                                )
                                .join("")}
                        </select>
                    </div>

                    <div class="form-field" style="flex:0 1 160px;">
                        <label for="sem-type-filter" class="form-label">File Type</label>
                        <select id="sem-type-filter" class="form-select">
                            <option value="">All Formats</option>
                            <option value="pdf">PDF</option>
                            <option value="docx">DOCX</option>
                            <option value="txt">TXT</option>
                            <option value="csv">CSV</option>
                            <option value="xlsx">XLSX</option>
                        </select>
                    </div>

                    <div class="form-field" style="flex:0 1 120px;">
                        <label for="sem-topk-select" class="form-label">Top-K</label>
                        <select id="sem-topk-select" class="form-select">
                            <option value="3">3</option>
                            <option value="5" selected>5</option>
                            <option value="10">10</option>
                            <option value="15">15</option>
                            <option value="20">20</option>
                        </select>
                    </div>
                </div>
            </form>
        </section>

        <section id="sem-results-section" class="card hidden">
            <div class="card-header">
                <div>
                    <h2 id="sem-results-heading" class="card-title">Search Results</h2>
                    <p id="sem-results-sub" class="card-subtitle"></p>
                </div>
            </div>
            <div id="sem-results-list" class="simple-list"></div>
        </section>
    `;

    const form = container.querySelector("#sem-search-form");
    const queryInput = container.querySelector("#sem-query-input");
    const clearBtn = container.querySelector("#sem-clear-btn");
    const submitBtn = container.querySelector("#sem-submit-btn");
    const docFilter = container.querySelector("#sem-doc-filter");
    const typeFilter = container.querySelector("#sem-type-filter");
    const topkSelect = container.querySelector("#sem-topk-select");

    const resultsSection = container.querySelector("#sem-results-section");
    const resultsHeading = container.querySelector("#sem-results-heading");
    const resultsSub = container.querySelector("#sem-results-sub");
    const resultsList = container.querySelector("#sem-results-list");

    clearBtn.addEventListener("click", () => {
        queryInput.value = "";
        docFilter.value = "";
        typeFilter.value = "";
        resultsSection.classList.add("hidden");
        resultsList.innerHTML = "";
        queryInput.focus();
    });

    form.addEventListener("submit", async (e) => {
        e.preventDefault();
        const query = queryInput.value.trim();
        if (!query) {
            showToast("Please enter a search query.", "warning");
            queryInput.focus();
            return;
        }

        submitBtn.disabled = true;
        submitBtn.textContent = "Searching...";
        resultsSection.classList.remove("hidden");
        resultsHeading.textContent = "Searching...";
        resultsSub.textContent = "";
        resultsList.innerHTML = `<div class="empty-state"><span class="spinner"></span></div>`;

        try {
            const payload = {
                query,
                top_k: Number(topkSelect.value || 5),
                document_id: docFilter.value || null,
                file_type: typeFilter.value || null,
            };
            const data = await api.searchDocuments(payload);

            resultsHeading.textContent = `Results (${data.total_results})`;
            resultsSub.textContent = `Query: "${data.query}" · Top-K: ${data.top_k} · Mode: ${(data.retrieval_mode || "dense").toUpperCase()} · Reranked: ${data.reranked ? "Yes" : "No"}`;

            if (!data.results || data.results.length === 0) {
                resultsList.innerHTML = `
                    <div class="empty-state">
                        <p class="empty-state-title">No matching chunks found</p>
                        <p class="empty-state-desc">${escapeHtml(data.message || "Try indexing more documents or broadening your query.")}</p>
                    </div>
                `;
                return;
            }

            resultsList.innerHTML = data.results
                .map((item, idx) => {
                    const tags = [
                        `#${idx + 1}`,
                        item.document_name,
                        item.file_type.toUpperCase(),
                        `Chunk ${item.chunk_index}`,
                    ];
                    if (item.page_number != null) tags.push(`Page ${item.page_number}`);
                    if (item.sheet_name) tags.push(`Sheet: ${item.sheet_name}`);

                    return `
                        <article class="result-card">
                            <div class="result-card-header">
                                <div class="toolbar-group">
                                    ${tags.map((t) => `<span class="badge">${escapeHtml(t)}</span>`).join("")}
                                </div>
                                <div class="toolbar-group">
                                    <span class="badge badge-info" title="ChromaDB cosine distance (lower = closer semantic match)">
                                        Cosine Distance: ${Number(item.cosine_distance).toFixed(4)}
                                    </span>
                                    ${
                                        item.bm25_score != null
                                            ? `<span class="badge" title="BM25 keyword relevance score">BM25: ${Number(item.bm25_score).toFixed(3)}</span>`
                                            : ""
                                    }
                                    ${
                                        item.reranker_score != null
                                            ? `<span class="badge info" title="Cross-encoder logit score (higher = stronger relevance; not a probability)">Rerank: ${Number(item.reranker_score).toFixed(3)}</span>`
                                            : ""
                                    }
                                    <button type="button" class="btn btn-secondary btn-sm" data-open-doc="${escapeHtml(item.document_id)}">
                                        Open Document
                                    </button>
                                </div>
                            </div>
                            <div class="item-meta">Document ID: <code>${escapeHtml(item.document_id)}</code> · Chunk ID: <code>${escapeHtml(item.chunk_id)}</code></div>
                            <pre class="code-viewer" style="max-height:240px;">${escapeHtml(item.chunk_text)}</pre>
                        </article>
                    `;
                })
                .join("");

            resultsList.querySelectorAll("[data-open-doc]").forEach((btn) => {
                btn.addEventListener("click", () =>
                    ctx.navigate(`documents/${btn.getAttribute("data-open-doc")}`)
                );
            });
        } catch (err) {
            resultsHeading.textContent = "Search Error";
            resultsList.innerHTML = `<div class="alert alert-error">${escapeHtml(err.message)}</div>`;
            showToast(err.message, "error");
        } finally {
            submitBtn.disabled = false;
            submitBtn.textContent = "Search";
        }
    });
}
