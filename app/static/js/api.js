/**
 * Centralized API client for DocuMind AI FastAPI backend.
 * Keeps all network error handling, JSON parsing, and endpoint paths in one place.
 */

let csrfToken = sessionStorage.getItem("documind_csrf") || "";
let unauthorizedHandler = null;

export function setCsrfToken(token) {
    csrfToken = token || "";
    if (csrfToken) {
        sessionStorage.setItem("documind_csrf", csrfToken);
    } else {
        sessionStorage.removeItem("documind_csrf");
    }
}

export function setUnauthorizedHandler(fn) {
    unauthorizedHandler = fn;
}

async function request(url, options = {}) {
    const method = (options.method || "GET").toUpperCase();
    const headers = {
        ...(options.body && !(options.body instanceof FormData)
            ? { "Content-Type": "application/json" }
            : {}),
        ...(csrfToken && ["POST", "PUT", "PATCH", "DELETE"].includes(method)
            ? { "X-CSRF-Token": csrfToken }
            : {}),
        ...(options.headers || {}),
    };

    const config = {
        credentials: "same-origin",
        ...options,
        headers,
    };

    let response;
    try {
        response = await fetch(url, config);
    } catch (networkErr) {
        throw new Error("Unable to reach the DocuMind AI server. Verify the backend is running.");
    }

    const contentType = response.headers.get("content-type") || "";
    const payload = contentType.includes("application/json")
        ? await response.json().catch(() => ({}))
        : await response.text().catch(() => "");

    if (response.status === 401 && !url.startsWith("/api/auth/") && typeof unauthorizedHandler === "function") {
        unauthorizedHandler();
    }

    if (!response.ok) {
        let message = "Request failed.";
        if (payload && typeof payload === "object") {
            if (typeof payload.detail === "string") {
                message = payload.detail;
            } else if (Array.isArray(payload.detail)) {
                message = payload.detail.map((d) => d.msg || JSON.stringify(d)).join("; ");
            } else if (typeof payload.message === "string") {
                message = payload.message;
            }
        } else if (typeof payload === "string" && payload.trim()) {
            message = payload;
        }
        const err = new Error(message);
        err.status = response.status;
        err.payload = payload;
        throw err;
    }

    return payload;
}

export function uploadDocumentsWithProgress(files, onProgress, replaceExisting = false) {
    return new Promise((resolve, reject) => {
        const formData = new FormData();
        for (const file of files) {
            formData.append("files", file);
        }

        const xhr = new XMLHttpRequest();
        const url = replaceExisting
            ? "/api/documents/upload?replace_existing=true"
            : "/api/documents/upload";
        xhr.open("POST", url);
        xhr.withCredentials = true;
        if (csrfToken) {
            xhr.setRequestHeader("X-CSRF-Token", csrfToken);
        }

        xhr.upload.addEventListener("progress", (event) => {
            if (event.lengthComputable && typeof onProgress === "function") {
                const percent = Math.round((event.loaded / event.total) * 100);
                onProgress(percent);
            }
        });

        xhr.addEventListener("load", () => {
            let data = {};
            try {
                data = JSON.parse(xhr.responseText || "{}");
            } catch {
                data = {};
            }
            if (xhr.status >= 200 && xhr.status < 300) {
                resolve(data);
            } else {
                const err = new Error(
                    data.message || data.detail || `Upload failed with status ${xhr.status}.`
                );
                err.status = xhr.status;
                err.payload = data;
                reject(err);
            }
        });

        xhr.addEventListener("error", () => {
            reject(new Error("Network error while uploading documents."));
        });

        xhr.send(formData);
    });
}

export const api = {
    // Auth
    getAuthMe: () => request("/api/auth/me"),
    register: (username, password) =>
        request("/api/auth/register", { method: "POST", body: JSON.stringify({ username, password }) }),
    login: (username, password) =>
        request("/api/auth/login", { method: "POST", body: JSON.stringify({ username, password }) }),
    logout: () => request("/api/auth/logout", { method: "POST" }),

    // System, Metrics, Evaluation & Backups
    getHealth: () => request("/health"),
    getLLMStatus: () => request("/api/llm/status"),
    getVectorStoreStats: () => request("/api/vector-store/stats"),
    getSettings: () => request("/api/settings"),
    updateSettings: (payload) =>
        request("/api/settings", { method: "PATCH", body: JSON.stringify(payload) }),
    getMetrics: () => request("/api/metrics"),
    createBackup: () => request("/api/backup/create", { method: "POST" }),
    listBackups: () => request("/api/backup/list"),
    restoreBackup: (backupName) =>
        request(`/api/backup/restore/${encodeURIComponent(backupName)}`, { method: "POST" }),
    runEvaluation: () => request("/api/evaluation/run", { method: "POST" }),

    // Documents (Phase 1)
    listDocuments: () => request("/api/documents"),
    getDocument: (docId) => request(`/api/documents/${encodeURIComponent(docId)}`),
    getDocumentChunks: (docId) => request(`/api/documents/${encodeURIComponent(docId)}/chunks`),
    deleteDocument: (docId) =>
        request(`/api/documents/${encodeURIComponent(docId)}`, { method: "DELETE" }),

    // Indexing & Search (Phase 2)
    indexDocument: (docId) =>
        request(`/api/indexing/${encodeURIComponent(docId)}`, { method: "POST" }),
    indexAllDocuments: () => request("/api/indexing/all", { method: "POST" }),
    getIndexingStatus: () => request("/api/indexing/status"),
    deleteDocumentIndex: (docId) =>
        request(`/api/indexing/${encodeURIComponent(docId)}`, { method: "DELETE" }),
    searchDocuments: (payload) =>
        request("/api/search", { method: "POST", body: JSON.stringify(payload) }),
    getIndexedDocumentChunks: (docId) =>
        request(`/api/search/document/${encodeURIComponent(docId)}`),

    // Chat & Conversation Memory (Phase 3)
    sendChat: (payload) => request("/api/chat", { method: "POST", body: JSON.stringify(payload) }),
    createConversation: () => request("/api/chat/new", { method: "POST" }),
    listConversations: () => request("/api/chat/conversations"),
    getConversationHistory: (convId) =>
        request(`/api/chat/history/${encodeURIComponent(convId)}`),
    renameConversation: (convId, title) =>
        request(`/api/chat/conversations/${encodeURIComponent(convId)}`, {
            method: "PATCH",
            body: JSON.stringify({ title }),
        }),
    clearConversation: (convId) =>
        request(`/api/chat/clear/${encodeURIComponent(convId)}`, { method: "POST" }),
    deleteConversation: (convId) =>
        request(`/api/chat/conversations/${encodeURIComponent(convId)}`, { method: "DELETE" }),
};
