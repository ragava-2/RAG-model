/**
 * DocuMind AI — Phase 4 SPA Router, Application Shell & State Orchestrator.
 */

import { api, setCsrfToken, setUnauthorizedHandler } from "./api.js";
import { renderChatPage } from "./chat.js";
import { renderDashboardPage } from "./dashboard.js";
import { renderDocumentDetailsPage, renderDocumentsPage } from "./documents.js";
import { renderHistoryPage } from "./history.js";
import { renderIndexingPage } from "./indexing.js";
import { renderSearchPage } from "./search.js";
import { renderSettingsPage } from "./settings.js";
import { formatNumber, showToast } from "./utils.js";

const ROUTE_META = {
    dashboard: { breadcrumb: "DocuMind AI / Dashboard", title: "Dashboard Overview" },
    chat: { breadcrumb: "DocuMind AI / AI Chat", title: "AI Document Chat" },
    documents: { breadcrumb: "DocuMind AI / Documents", title: "Document Library" },
    search: { breadcrumb: "DocuMind AI / Semantic Search", title: "Semantic Search" },
    indexing: { breadcrumb: "DocuMind AI / Indexing", title: "Indexing Management" },
    history: { breadcrumb: "DocuMind AI / Conversation History", title: "Conversation History" },
    settings: { breadcrumb: "DocuMind AI / Settings", title: "Application Settings" },
};

const appLayout = document.getElementById("app-layout");
const sidebarBackdrop = document.getElementById("sidebar-backdrop");
const sidebarCollapseBtn = document.getElementById("sidebar-collapse-btn");
const mobileMenuBtn = document.getElementById("mobile-menu-btn");
const sidebarNewChatBtn = document.getElementById("sidebar-new-chat-btn");
const navItems = Array.from(document.querySelectorAll(".nav-item[data-route]"));

const pageBreadcrumbEl = document.getElementById("page-breadcrumb");
const pageTitleEl = document.getElementById("page-title");
const pageContainer = document.getElementById("page-container");

const topbarDocCount = document.getElementById("topbar-doc-count");
const topbarVectorStatus = document.getElementById("topbar-vector-status");
const topbarGroqStatus = document.getElementById("topbar-groq-status");

const appMenuBtn = document.getElementById("app-menu-btn");
const appMenuDropdown = document.getElementById("app-menu-dropdown");
const menuRefreshBtn = document.getElementById("menu-refresh-btn");
const menuSettingsBtn = document.getElementById("menu-settings-btn");
const menuAuthDivider = document.getElementById("menu-auth-divider");
const menuUserInfo = document.getElementById("menu-user-info");
const menuUsernameLabel = document.getElementById("menu-username-label");
const menuLogoutBtn = document.getElementById("menu-logout-btn");

const authOverlay = document.getElementById("auth-overlay");
const authTabLogin = document.getElementById("auth-tab-login");
const authTabRegister = document.getElementById("auth-tab-register");
const authForm = document.getElementById("auth-form");
const authUsernameInput = document.getElementById("auth-username");
const authPasswordInput = document.getElementById("auth-password");
const authErrorMsg = document.getElementById("auth-error-msg");
const authSubmitBtn = document.getElementById("auth-submit-btn");

const state = {
    activeConversationId: null,
    docDetailsTab: "overview",
    maxUploadMb: 25,
    authEnabled: false,
    currentUser: null,
    authMode: "login",
};

function setBreadcrumb(breadcrumb, title) {
    pageBreadcrumbEl.textContent = breadcrumb;
    pageTitleEl.textContent = title;
}

function closeMobileNav() {
    appLayout.classList.remove("mobile-nav-open");
    sidebarBackdrop.classList.add("hidden");
}

function openMobileNav() {
    appLayout.classList.add("mobile-nav-open");
    sidebarBackdrop.classList.remove("hidden");
}

function updateActiveNav(baseRoute) {
    for (const btn of navItems) {
        btn.classList.toggle("active", btn.getAttribute("data-route") === baseRoute);
    }
}

async function refreshTopbar() {
    try {
        const [health, docsRes, vecStats, llmStatus] = await Promise.all([
            api.getHealth(),
            api.listDocuments(),
            api.getVectorStoreStats(),
            api.getLLMStatus(),
        ]);

        state.maxUploadMb = health.max_upload_size_mb || 25;

        const docCount = docsRes.total_documents || 0;
        topbarDocCount.className = "status-pill ok";
        topbarDocCount.innerHTML = `<span class="dot"></span><span>${formatNumber(docCount)} Doc${docCount === 1 ? "" : "s"}</span>`;

        if (vecStats.status === "ready") {
            topbarVectorStatus.className = "status-pill ok";
            topbarVectorStatus.innerHTML = `<span class="dot"></span><span>Vector DB: Ready (${formatNumber(vecStats.total_stored_chunks)})</span>`;
        } else {
            topbarVectorStatus.className = "status-pill warn";
            topbarVectorStatus.innerHTML = `<span class="dot"></span><span>Vector DB: ${vecStats.status}</span>`;
        }

        if (llmStatus.configured) {
            topbarGroqStatus.className = "status-pill ok";
            topbarGroqStatus.innerHTML = `<span class="dot"></span><span>Groq: Ready</span>`;
        } else {
            topbarGroqStatus.className = "status-pill err";
            topbarGroqStatus.innerHTML = `<span class="dot"></span><span>Groq: Key Missing</span>`;
        }
    } catch {
        topbarVectorStatus.className = "status-pill err";
        topbarVectorStatus.innerHTML = `<span class="dot"></span><span>Backend Offline</span>`;
    }
}

function parseHashRoute() {
    const raw = (window.location.hash || "#dashboard").replace(/^#/, "").trim();
    if (!raw) return { base: "dashboard", param: null };
    const [base, param] = raw.split("/");
    return { base: base || "dashboard", param: param || null };
}

const ctx = {
    state,
    navigate,
    refreshTopbar,
    setBreadcrumb,
};

let renderSeq = 0;

async function renderCurrentRoute() {
    const seq = ++renderSeq;
    const { base, param } = parseHashRoute();
    const resolvedBase = ROUTE_META[base] ? base : "dashboard";
    const meta = ROUTE_META[resolvedBase];

    updateActiveNav(resolvedBase);
    setBreadcrumb(meta.breadcrumb, meta.title);
    closeMobileNav();

    // Scroll main container back to top on view change
    window.scrollTo({ top: 0, behavior: "instant" });

    if (resolvedBase === "documents" && param) {
        await renderDocumentDetailsPage(pageContainer, ctx, param);
    } else if (resolvedBase === "dashboard") {
        await renderDashboardPage(pageContainer, ctx);
    } else if (resolvedBase === "chat") {
        await renderChatPage(pageContainer, ctx);
    } else if (resolvedBase === "documents") {
        await renderDocumentsPage(pageContainer, ctx);
    } else if (resolvedBase === "search") {
        await renderSearchPage(pageContainer, ctx);
    } else if (resolvedBase === "indexing") {
        await renderIndexingPage(pageContainer, ctx);
    } else if (resolvedBase === "history") {
        await renderHistoryPage(pageContainer, ctx);
    } else if (resolvedBase === "settings") {
        await renderSettingsPage(pageContainer, ctx);
    }

    if (seq !== renderSeq) return;
}

function navigate(routePath) {
    const targetHash = `#${routePath.replace(/^#/, "")}`;
    if (window.location.hash === targetHash) {
        renderCurrentRoute();
    } else {
        window.location.hash = targetHash;
    }
}

// Sidebar & Topbar Events
sidebarCollapseBtn.addEventListener("click", () => {
    appLayout.classList.toggle("sidebar-collapsed");
});

mobileMenuBtn.addEventListener("click", openMobileNav);
sidebarBackdrop.addEventListener("click", closeMobileNav);

for (const btn of navItems) {
    btn.addEventListener("click", () => {
        navigate(btn.getAttribute("data-route"));
    });
}

sidebarNewChatBtn.addEventListener("click", async () => {
    try {
        const created = await api.createConversation();
        state.activeConversationId = created.conversation_id;
        navigate("chat");
    } catch (err) {
        showToast(err.message, "error");
    }
});

appMenuBtn.addEventListener("click", (e) => {
    e.stopPropagation();
    const isHidden = appMenuDropdown.classList.toggle("hidden");
    appMenuBtn.setAttribute("aria-expanded", String(!isHidden));
});

document.addEventListener("click", (e) => {
    if (!appMenuDropdown.contains(e.target) && e.target !== appMenuBtn) {
        appMenuDropdown.classList.add("hidden");
        appMenuBtn.setAttribute("aria-expanded", "false");
    }
});

menuRefreshBtn.addEventListener("click", async () => {
    appMenuDropdown.classList.add("hidden");
    await refreshTopbar();
    await renderCurrentRoute();
    showToast("Workspace refreshed.", "success");
});

menuSettingsBtn.addEventListener("click", () => {
    appMenuDropdown.classList.add("hidden");
    navigate("settings");
});

function setAuthMode(mode) {
    state.authMode = mode;
    const isRegister = mode === "register";
    authTabLogin.className = `btn btn-sm ${isRegister ? "btn-secondary" : "btn-primary"}`;
    authTabRegister.className = `btn btn-sm ${isRegister ? "btn-primary" : "btn-secondary"}`;
    authTabLogin.setAttribute("aria-selected", String(!isRegister));
    authTabRegister.setAttribute("aria-selected", String(isRegister));
    authPasswordInput.setAttribute("autocomplete", isRegister ? "new-password" : "current-password");
    authSubmitBtn.textContent = isRegister ? "Create Account" : "Sign In";
    authErrorMsg.classList.add("hidden");
    authErrorMsg.textContent = "";
}

function updateUserMenuUI() {
    if (state.authEnabled && state.currentUser) {
        menuAuthDivider.classList.remove("hidden");
        menuUserInfo.classList.remove("hidden");
        menuLogoutBtn.classList.remove("hidden");
        menuUsernameLabel.textContent = state.currentUser.username;
    } else {
        menuAuthDivider.classList.add("hidden");
        menuUserInfo.classList.add("hidden");
        menuLogoutBtn.classList.add("hidden");
        menuUsernameLabel.textContent = "";
    }
}

function showAuthOverlay(reason = "") {
    if (reason) {
        authErrorMsg.textContent = reason;
        authErrorMsg.classList.remove("hidden");
    } else {
        authErrorMsg.classList.add("hidden");
        authErrorMsg.textContent = "";
    }
    authOverlay.classList.remove("hidden");
    authUsernameInput.focus();
}

function hideAuthOverlay() {
    authOverlay.classList.add("hidden");
    authErrorMsg.classList.add("hidden");
    authErrorMsg.textContent = "";
    authPasswordInput.value = "";
}

authTabLogin.addEventListener("click", () => setAuthMode("login"));
authTabRegister.addEventListener("click", () => setAuthMode("register"));

authForm.addEventListener("submit", async (e) => {
    e.preventDefault();
    const username = authUsernameInput.value.trim();
    const password = authPasswordInput.value;
    if (!username || !password) return;

    authSubmitBtn.disabled = true;
    authErrorMsg.classList.add("hidden");
    try {
        const res =
            state.authMode === "register"
                ? await api.register(username, password)
                : await api.login(username, password);
        setCsrfToken(res.csrf_token || "");
        state.currentUser = res.user;
        hideAuthOverlay();
        updateUserMenuUI();
        showToast(`Signed in as ${res.user.username}.`, "success");
        await refreshTopbar();
        await renderCurrentRoute();
    } catch (err) {
        authErrorMsg.textContent = err.message || "Authentication failed.";
        authErrorMsg.classList.remove("hidden");
    } finally {
        authSubmitBtn.disabled = false;
    }
});

menuLogoutBtn.addEventListener("click", async () => {
    appMenuDropdown.classList.add("hidden");
    try {
        await api.logout();
    } catch {
        // Ignore network/session errors on sign out
    }
    setCsrfToken("");
    state.currentUser = null;
    state.activeConversationId = null;
    updateUserMenuUI();
    showAuthOverlay();
});

setUnauthorizedHandler(() => {
    if (state.authEnabled) {
        setCsrfToken("");
        state.currentUser = null;
        updateUserMenuUI();
        showAuthOverlay("Your session has expired. Please sign in again.");
    }
});

window.addEventListener("hashchange", renderCurrentRoute);

async function bootstrapApp() {
    try {
        const authStatus = await api.getAuthMe();
        state.authEnabled = Boolean(authStatus.auth_enabled);
        state.currentUser = authStatus.user || null;
        updateUserMenuUI();

        if (state.authEnabled && !authStatus.authenticated) {
            showAuthOverlay();
            return;
        }
    } catch {
        // Fallback if backend is unreachable; topbar will show offline state
    }

    await refreshTopbar();
    await renderCurrentRoute();
}

bootstrapApp();
