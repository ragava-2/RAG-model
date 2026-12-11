# Security Architecture (`DocuMind AI`)

DocuMind AI implements layered application security controls for multi-user isolation, upload safety, prompt-injection defense, and secret hygiene.

## 1. Authentication & Session Security (`app/security/auth.py`)

- **Password Hashing:** `argon2-cffi` (Argon2id) per-user salted hashes stored in SQLite (`data/auth.db`).
- **Signed Tokens:** HMAC-SHA256 tokens (`AUTH_SECRET_KEY`, auto-generated ephemereally only if omitted in local dev—always set a fixed strong `AUTH_SECRET_KEY` in `.env` for production) with `jti` revocation persisted in SQLite (`revoked_tokens`).
- **Cookie & Bearer Support:** Browser clients receive an `HttpOnly; SameSite=Lax` cookie (`documind_session`) paired with a double-submit `X-CSRF-Token` check on mutating requests (`POST`, `PUT`, `PATCH`, `DELETE`). Programmatic API clients may pass `Authorization: Bearer <token>`.
- **Toggle:** `AUTH_ENABLED=true` by default for protected deployments.

## 2. Multi-User Ownership Isolation

Every user has a distinct `user_id` enforced end-to-end:
- **Documents:** Filtered by `owner_id` in `data/documents/*.json`; cross-user `/api/documents/{id}` requests return `404`.
- **ChromaDB Vectors & BM25:** Indexed chunk metadata stores `owner_id`; all semantic, hybrid, and document-specific searches filter strictly by `owner_id`.
- **Conversations:** `conversations.owner_id` prevents listing, viewing, modifying, or deleting another user's chats.

## 3. API, Transport & Content Hardening

- **CORS:** Explicit origin allowlist via `CORS_ALLOWED_ORIGINS`.
- **Security Headers:** `X-Content-Type-Options: nosniff`, `X-Frame-Options: DENY`, `Referrer-Policy: strict-origin-when-cross-origin`, and strict `Content-Security-Policy` (`script-src 'self'`).
- **Rate Limiting:** Sliding-window per-IP/bucket limiter (`RATE_LIMIT_REQUESTS_PER_MINUTE`, `AUTH_RATE_LIMIT_PER_MINUTE`).
- **Upload Safety:** Path-traversal sanitization, 25 MB size enforcement (`MAX_UPLOAD_SIZE_MB`), magic-byte/archive validation, SHA-256 hash tracking (`file_hash`), and strict non-execution of uploads.
- **Prompt Injection Defense:** Retrieved text is wrapped inside `<document_context>` and marked untrusted data in `DOCUMIND_SYSTEM_PROMPT`; frontend chat rendering escapes HTML via `escapeHtml` before markdown formatting.
- **Zero Secret Leakage:** `GROQ_API_KEY` and `AUTH_SECRET_KEY` never appear in logs, error payloads, or `/api/settings`.
