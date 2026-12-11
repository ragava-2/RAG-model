/**
 * Shared formatting, XSS sanitization, safe Markdown rendering, toasts, and dialogs.
 */

export function escapeHtml(value) {
    const div = document.createElement("div");
    div.textContent = value == null ? "" : String(value);
    return div.innerHTML;
}

export function formatBytes(bytes) {
    if (!bytes || bytes <= 0) return "0 B";
    const units = ["B", "KB", "MB", "GB"];
    const idx = Math.min(Math.floor(Math.log(bytes) / Math.log(1024)), units.length - 1);
    const num = bytes / Math.pow(1024, idx);
    return `${num.toFixed(idx === 0 ? 0 : 1)} ${units[idx]}`;
}

export function formatNumber(num) {
    return Number(num || 0).toLocaleString();
}

export function formatDateTime(isoStr) {
    if (!isoStr) return "—";
    const d = new Date(isoStr);
    if (Number.isNaN(d.getTime())) return "—";
    return d.toLocaleString([], {
        year: "numeric",
        month: "short",
        day: "numeric",
        hour: "2-digit",
        minute: "2-digit",
    });
}

export function formatShortTime(isoStr) {
    if (!isoStr) return "";
    const d = new Date(isoStr);
    if (Number.isNaN(d.getTime())) return "";
    return d.toLocaleTimeString([], { hour: "2-digit", minute: "2-digit" });
}

export function debounce(fn, delayMs = 220) {
    let timer = null;
    return (...args) => {
        if (timer) clearTimeout(timer);
        timer = setTimeout(() => fn(...args), delayMs);
    };
}

/**
 * Render Markdown safely without allowing raw HTML/XSS injection.
 * Everything is HTML-escaped BEFORE formatting inline code, bold, lists, or code blocks.
 */
export function renderSafeMarkdown(rawText) {
    const escaped = escapeHtml(rawText || "");
    const codeBlocks = [];

    // Preserve fenced code blocks safely
    const withPlaceholders = escaped.replace(
        /```([a-zA-Z0-9_-]*)\n([\s\S]*?)```/g,
        (_, lang, code) => {
            const idx = codeBlocks.length;
            const langAttr = lang ? ` data-lang="${lang}"` : "";
            codeBlocks.push(`<pre class="md-code-block"><code${langAttr}>${code.trimEnd()}</code></pre>`);
            return `\n@@CODEBLOCK_${idx}@@\n`;
        }
    );

    const lines = withPlaceholders.split("\n");
    const htmlParts = [];
    let listType = null; // "ul" | "ol" | null

    const formatInline = (line) =>
        line
            .replace(/`([^`]+)`/g, '<code class="md-code-inline">$1</code>')
            .replace(/\*\*([^*]+)\*\*/g, "<strong>$1</strong>")
            .replace(/\*([^*]+)\*/g, "<em>$1</em>");

    const closeList = () => {
        if (listType) {
            htmlParts.push(`</${listType}>`);
            listType = null;
        }
    };

    for (const rawLine of lines) {
        const line = rawLine.trim();

        const codeMatch = line.match(/^@@CODEBLOCK_(\d+)@@$/);
        if (codeMatch) {
            closeList();
            htmlParts.push(codeBlocks[Number(codeMatch[1])] || "");
            continue;
        }

        if (!line) {
            closeList();
            continue;
        }

        const headingMatch = line.match(/^(#{1,4})\s+(.+)$/);
        if (headingMatch) {
            closeList();
            const level = Math.min(headingMatch[1].length + 1, 4);
            htmlParts.push(`<h${level}>${formatInline(headingMatch[2])}</h${level}>`);
            continue;
        }

        const ulMatch = line.match(/^[-*]\s+(.+)$/);
        if (ulMatch) {
            if (listType !== "ul") {
                closeList();
                listType = "ul";
                htmlParts.push("<ul>");
            }
            htmlParts.push(`<li>${formatInline(ulMatch[1])}</li>`);
            continue;
        }

        const olMatch = line.match(/^\d+\.\s+(.+)$/);
        if (olMatch) {
            if (listType !== "ol") {
                closeList();
                listType = "ol";
                htmlParts.push("<ol>");
            }
            htmlParts.push(`<li>${formatInline(olMatch[1])}</li>`);
            continue;
        }

        closeList();
        htmlParts.push(`<p>${formatInline(line)}</p>`);
    }

    closeList();
    return `<div class="md-body">${htmlParts.join("")}</div>`;
}

export function getProcessBadge(status) {
    if (status === "processed") return '<span class="badge badge-success">Processed</span>';
    if (status === "ocr_required") return '<span class="badge badge-warning">OCR Required</span>';
    if (status === "empty") return '<span class="badge badge-warning">Empty</span>';
    return '<span class="badge badge-error">Failed</span>';
}

export function getIndexBadge(indexingStatus) {
    if (indexingStatus === "indexed") return '<span class="badge badge-success">Indexed</span>';
    if (indexingStatus === "failed") return '<span class="badge badge-error">Index Failed</span>';
    return '<span class="badge badge-warning">Pending Index</span>';
}

export function showToast(message, variant = "info", durationMs = 4200) {
    const container = document.getElementById("toast-container");
    if (!container) return;

    const toast = document.createElement("div");
    toast.className = `toast ${variant}`;
    toast.innerHTML = `
        <span>${escapeHtml(message)}</span>
        <button type="button" class="btn btn-ghost btn-sm" aria-label="Dismiss notification">✕</button>
    `;
    const closeBtn = toast.querySelector("button");
    const dismiss = () => toast.remove();
    closeBtn.addEventListener("click", dismiss);

    container.appendChild(toast);
    if (durationMs > 0) {
        setTimeout(dismiss, durationMs);
    }
}

export function showConfirmDialog({
    title = "Confirm Action",
    message = "Are you sure?",
    confirmLabel = "Confirm",
    dangerous = true,
}) {
    return new Promise((resolve) => {
        const modal = document.getElementById("confirm-modal");
        const titleEl = document.getElementById("confirm-title");
        const msgEl = document.getElementById("confirm-message");
        const inputWrap = document.getElementById("confirm-input-wrap");
        const okBtn = document.getElementById("confirm-ok-btn");
        const cancelBtn = document.getElementById("confirm-cancel-btn");

        titleEl.textContent = title;
        msgEl.textContent = message;
        inputWrap.classList.add("hidden");
        okBtn.textContent = confirmLabel;
        okBtn.className = dangerous ? "btn btn-danger" : "btn btn-primary";
        modal.classList.remove("hidden");

        const cleanup = (result) => {
            modal.classList.add("hidden");
            okBtn.removeEventListener("click", onOk);
            cancelBtn.removeEventListener("click", onCancel);
            modal.removeEventListener("click", onBackdrop);
            resolve(result);
        };

        const onOk = () => cleanup(true);
        const onCancel = () => cleanup(false);
        const onBackdrop = (e) => {
            if (e.target === modal) cleanup(false);
        };

        okBtn.addEventListener("click", onOk);
        cancelBtn.addEventListener("click", onCancel);
        modal.addEventListener("click", onBackdrop);
    });
}

export function showPromptDialog({
    title = "Rename",
    message = "",
    defaultValue = "",
    confirmLabel = "Save",
}) {
    return new Promise((resolve) => {
        const modal = document.getElementById("confirm-modal");
        const titleEl = document.getElementById("confirm-title");
        const msgEl = document.getElementById("confirm-message");
        const inputWrap = document.getElementById("confirm-input-wrap");
        const inputEl = document.getElementById("confirm-text-input");
        const okBtn = document.getElementById("confirm-ok-btn");
        const cancelBtn = document.getElementById("confirm-cancel-btn");

        titleEl.textContent = title;
        msgEl.textContent = message;
        inputWrap.classList.remove("hidden");
        inputEl.value = defaultValue;
        okBtn.textContent = confirmLabel;
        okBtn.className = "btn btn-primary";
        modal.classList.remove("hidden");
        inputEl.focus();
        inputEl.select();

        const cleanup = (val) => {
            modal.classList.add("hidden");
            inputWrap.classList.add("hidden");
            okBtn.removeEventListener("click", onOk);
            cancelBtn.removeEventListener("click", onCancel);
            inputEl.removeEventListener("keydown", onKey);
            modal.removeEventListener("click", onBackdrop);
            resolve(val);
        };

        const onOk = () => cleanup(inputEl.value.trim() || null);
        const onCancel = () => cleanup(null);
        const onKey = (e) => {
            if (e.key === "Enter") onOk();
            if (e.key === "Escape") onCancel();
        };
        const onBackdrop = (e) => {
            if (e.target === modal) cleanup(null);
        };

        okBtn.addEventListener("click", onOk);
        cancelBtn.addEventListener("click", onCancel);
        inputEl.addEventListener("keydown", onKey);
        modal.addEventListener("click", onBackdrop);
    });
}
