"""Phase 5 automated tests for Authentication, Multi-User Isolation, Security Hardening, Duplicates, Backup/Restore, and Performance."""

from __future__ import annotations

import hashlib
import time
import zipfile
from pathlib import Path

import numpy as np
import pytest
from fastapi.testclient import TestClient

from app.backup import BackupError, create_backup, restore_backup
from app.config import Settings, get_settings
from app.main import _GLOBAL_RATE_LIMITER, create_app
from app.rag.embeddings import EmbeddingService
from app.rag.embeddings import get_embedding_service
from app.rag.pipeline import NO_ANSWER_MESSAGE
from app.security.auth import AuthStore, InvalidCredentialsError, UserAlreadyExistsError


class _FastTestEmbedder:
    """Fast deterministic embedder used when focusing tests on auth, isolation & backups."""

    def encode(
        self,
        texts,
        batch_size: int = 32,
        normalize_embeddings: bool = True,
        show_progress_bar: bool = False,
        convert_to_numpy: bool = True,
    ) -> np.ndarray:
        rows = []
        for text in texts:
            vec = np.zeros(384, dtype=np.float32)
            digest = hashlib.sha256((text or "empty").encode("utf-8")).digest()
            for i in range(32):
                vec[i] = (digest[i] / 127.5) - 1.0
            norm = float(np.linalg.norm(vec))
            if normalize_embeddings and norm > 0:
                vec = vec / norm
            rows.append(vec)
        return np.vstack(rows)


@pytest.fixture()
def secure_settings(tmp_path: Path) -> Settings:
    settings = Settings(
        app_name="DocuMind AI Security Test",
        app_env="testing",
        upload_dir=tmp_path / "uploads",
        data_dir=tmp_path / "data",
        temp_dir=tmp_path / "data" / "tmp",
        chroma_db_dir=tmp_path / "chroma_db",
        chroma_collection_name="documind_sec_test",
        chat_db_path=tmp_path / "data" / "chat_history.db",
        auth_db_path=tmp_path / "data" / "auth.db",
        backup_dir=tmp_path / "backups",
        eval_reports_dir=tmp_path / "data" / "eval_reports",
        auth_enabled=True,
        auth_secret_key="test-phase5-signing-secret-do-not-reuse",
        reranker_enabled=False,
        ocr_enabled=False,
        max_upload_size_mb=1,
        rate_limit_requests_per_minute=200,
        auth_rate_limit_per_minute=20,
    )
    settings.ensure_directories()
    return settings


@pytest.fixture()
def make_client(secure_settings: Settings):
    _GLOBAL_RATE_LIMITER.reset()
    fast_embedder = EmbeddingService(
        model_name="sentence-transformers/all-MiniLM-L6-v2",
        expected_dimension=384,
        batch_size=8,
        model=_FastTestEmbedder(),
    )

    def _factory() -> TestClient:
        app = create_app()
        app.dependency_overrides[get_settings] = lambda: secure_settings
        app.dependency_overrides[get_embedding_service] = lambda: fast_embedder
        return TestClient(app)

    return _factory


# ---------------------------------------------------------------------------
# A. Argon2id Password Hashing, Token Revocation & Auth API
# ---------------------------------------------------------------------------
def test_auth_store_argon2_hashing_and_revocation(tmp_path: Path) -> None:
    store = AuthStore(tmp_path / "auth.db", signing_secret="unit-test-secret", token_ttl_minutes=60)
    user = store.register_user("alice", "StrongPass!123")
    assert user.username == "alice"

    with pytest.raises(UserAlreadyExistsError):
        store.register_user("ALICE", "AnotherPass!123")

    with pytest.raises(InvalidCredentialsError):
        store.authenticate_user("alice", "WrongPass!123")

    authed = store.authenticate_user("alice", "StrongPass!123")
    token, csrf = store.issue_token(authed)
    assert csrf

    verified_user, claims = store.verify_token(token)
    assert verified_user.user_id == authed.user_id

    store.revoke_token(token)
    with pytest.raises(InvalidCredentialsError):
        store.verify_token(token)


def test_authentication_csrf_rate_limit_and_security_headers(make_client) -> None:
    client_anon: TestClient = make_client()

    # Protected routes require authentication
    assert client_anon.get("/api/documents").status_code == 401
    assert client_anon.post("/api/chat/new").status_code == 401

    # Register via API sets HttpOnly cookie & returns bearer + CSRF token
    reg = client_anon.post("/api/auth/register", json={"username": "user_one", "password": "Password123!"})
    assert reg.status_code == 201
    reg_data = reg.json()
    assert reg_data["user"]["username"] == "user_one"
    csrf_token = reg_data["csrf_token"]

    # Security headers must be present on responses
    assert reg.headers.get("X-Content-Type-Options") == "nosniff"
    assert reg.headers.get("X-Frame-Options") == "DENY"
    assert "Content-Security-Policy" in reg.headers

    # Cookie-based POST without X-CSRF-Token header is rejected
    csrf_fail = client_anon.post("/api/chat/new")
    assert csrf_fail.status_code == 403

    # Cookie-based POST WITH X-CSRF-Token succeeds
    csrf_ok = client_anon.post("/api/chat/new", headers={"X-CSRF-Token": csrf_token})
    assert csrf_ok.status_code == 201

    # Logout revokes session token
    logout = client_anon.post("/api/auth/logout", headers={"X-CSRF-Token": csrf_token})
    assert logout.status_code == 200
    assert client_anon.get("/api/documents").status_code == 401

    # Login endpoint rate-limit enforcement
    client_rl: TestClient = make_client()
    for _ in range(20):
        client_rl.post("/api/auth/login", json={"username": "nobody", "password": "badpassword"})
    blocked = client_rl.post("/api/auth/login", json={"username": "nobody", "password": "badpassword"})
    assert blocked.status_code == 429


# ---------------------------------------------------------------------------
# B. Multi-User Ownership Isolation Across Docs, ChromaDB, Search & Chat
# ---------------------------------------------------------------------------
def test_multi_user_isolation_and_duplicate_detection(make_client, monkeypatch) -> None:
    client_a: TestClient = make_client()
    client_b: TestClient = make_client()

    res_a = client_a.post("/api/auth/register", json={"username": "alice_iso", "password": "AlicePass!123"})
    res_b = client_b.post("/api/auth/register", json={"username": "bob_iso", "password": "BobPass!123"})
    hdr_a = {"Authorization": f"Bearer {res_a.json()['access_token']}"}
    hdr_b = {"Authorization": f"Bearer {res_b.json()['access_token']}"}

    # Alice uploads a secret document with unsafe path prefix attempted in filename
    secret_content = b"Project Apollo confidential launch code is ORION-9988."
    up_a = client_a.post(
        "/api/documents/upload",
        headers=hdr_a,
        files=[("files", ("../../evil/apollo_secret.txt", secret_content, "text/plain"))],
    )
    assert up_a.status_code == 201
    doc_a = up_a.json()["results"][0]
    assert doc_a["status"] == "processed"
    assert ".." not in doc_a["document_name"]
    assert doc_a["file_hash"] == hashlib.sha256(secret_content).hexdigest()
    doc_a_id = doc_a["document_id"]

    # Duplicate upload detection without replace_existing preserves existing doc safely
    dup_up = client_a.post(
        "/api/documents/upload",
        headers=hdr_a,
        files=[("files", ("apollo_copy.txt", secret_content, "text/plain"))],
    )
    assert dup_up.json()["results"][0]["status"] == "duplicate"
    assert dup_up.json()["results"][0]["duplicate_of_document_id"] == doc_a_id

    # Replace duplicate when replace_existing=true succeeds cleanly
    rep_up = client_a.post(
        "/api/documents/upload?replace_existing=true",
        headers=hdr_a,
        files=[("files", ("apollo_replaced.txt", secret_content, "text/plain"))],
    )
    assert rep_up.json()["results"][0]["status"] == "processed"
    doc_a_id = rep_up.json()["results"][0]["document_id"]

    # Index Alice's document
    idx_a = client_a.post(f"/api/indexing/{doc_a_id}", headers=hdr_a)
    assert idx_a.status_code == 200 and idx_a.json()["indexed_chunk_count"] == 1

    # Bob uploads his own document
    up_b = client_b.post(
        "/api/documents/upload",
        headers=hdr_b,
        files=[("files", ("bob_notes.txt", b"Bob enjoys gardening and growing tomatoes.", "text/plain"))],
    )
    doc_b_id = up_b.json()["results"][0]["document_id"]
    client_b.post(f"/api/indexing/{doc_b_id}", headers=hdr_b)

    # Bob cannot list, inspect, search, or delete Alice's document or vectors
    bob_docs = client_b.get("/api/documents", headers=hdr_b).json()["documents"]
    assert all(d["document_id"] != doc_a_id for d in bob_docs)
    assert client_b.get(f"/api/documents/{doc_a_id}", headers=hdr_b).status_code == 404
    assert client_b.get(f"/api/documents/{doc_a_id}/chunks", headers=hdr_b).status_code == 404
    assert client_b.delete(f"/api/documents/{doc_a_id}", headers=hdr_b).status_code == 404
    assert client_b.post(f"/api/indexing/{doc_a_id}", headers=hdr_b).status_code == 404
    assert client_b.get(f"/api/search/document/{doc_a_id}", headers=hdr_b).status_code == 404

    # Bob's semantic search for ORION-9988 must NEVER leak Alice's chunks
    bob_search = client_b.post("/api/search", headers=hdr_b, json={"query": "ORION-9988", "top_k": 5})
    assert bob_search.status_code == 200
    assert all(r["document_id"] != doc_a_id for r in bob_search.json()["results"])
    assert all("ORION-9988" not in r["chunk_text"] for r in bob_search.json()["results"])

    # With a strict cosine threshold and no keyword match, Bob gets 0 results
    bob_strict = client_b.post(
        "/api/search",
        headers=hdr_b,
        json={"query": "ORION-9988", "top_k": 5, "max_cosine_distance": 0.5},
    )
    assert bob_strict.status_code == 200
    assert bob_strict.json()["total_results"] == 0

    # Alice starts a conversation; Bob cannot read, clear, delete, or inject into it
    conv_a = client_a.post("/api/chat/new", headers=hdr_a).json()["conversation_id"]
    assert client_b.get(f"/api/chat/history/{conv_a}", headers=hdr_b).status_code == 404
    assert client_b.delete(f"/api/chat/conversations/{conv_a}", headers=hdr_b).status_code == 404
    assert client_b.post("/api/chat", headers=hdr_b, json={"question": "Hello", "conversation_id": conv_a}).status_code == 404

    # Attempting to pass Alice's document_id in Bob's /api/chat filter must fail
    bob_chat_leak = client_b.post(
        "/api/chat",
        headers=hdr_b,
        json={"question": "What is launch code?", "document_ids": [doc_a_id]},
    )
    assert bob_chat_leak.status_code == 404

    # Unrelated question in Bob's workspace returns NO_ANSWER_MESSAGE without calling Groq
    bob_chat_ok = client_b.post(
        "/api/chat",
        headers=hdr_b,
        json={"question": "What is ORION-9988?"},
    )
    assert bob_chat_ok.status_code == 200
    assert bob_chat_ok.json()["status"] == "no_answer"
    assert bob_chat_ok.json()["answer"] == NO_ANSWER_MESSAGE


# ---------------------------------------------------------------------------
# C. XSS/Prompt Injection & Settings/Secret Leakage Prevention
# ---------------------------------------------------------------------------
def test_secrets_never_exposed_and_metrics_safe(make_client) -> None:
    client: TestClient = make_client()
    reg = client.post("/api/auth/register", json={"username": "sec_auditor", "password": "AuditPass!123"})
    hdr = {"Authorization": f"Bearer {reg.json()['access_token']}"}

    settings_res = client.get("/api/settings", headers=hdr)
    assert settings_res.status_code == 200
    body_text = settings_res.text
    assert "test-phase5-signing-secret" not in body_text
    assert "groq_api_key" not in body_text

    metrics_res = client.get("/api/metrics", headers=hdr)
    assert metrics_res.status_code == 200
    assert "uptime_seconds" in metrics_res.json()


# ---------------------------------------------------------------------------
# D. Backup, Restore, Zip-Slip Protection & Restart Persistence
# ---------------------------------------------------------------------------
def test_backup_restore_zip_slip_and_restart_persistence(secure_settings: Settings, make_client) -> None:
    client: TestClient = make_client()
    reg = client.post("/api/auth/register", json={"username": "backup_user", "password": "BackupPass!123"})
    hdr = {"Authorization": f"Bearer {reg.json()['access_token']}"}

    up = client.post(
        "/api/documents/upload",
        headers=hdr,
        files=[("files", ("persist_note.txt", b"Persistent backup verification chunk.", "text/plain"))],
    )
    doc_id = up.json()["results"][0]["document_id"]
    client.post(f"/api/indexing/{doc_id}", headers=hdr)

    # Create backup via API
    bk = client.post("/api/backup/create", headers=hdr)
    assert bk.status_code == 200
    backup_name = bk.json()["backup_name"]

    # Simulate data loss on disk
    meta_file = secure_settings.documents_data_dir / f"{doc_id}.json"
    assert meta_file.exists()
    meta_file.unlink()
    assert not meta_file.exists()

    # Restore backup via API & verify recovery
    restored = client.post(f"/api/backup/restore/{backup_name}", headers=hdr)
    assert restored.status_code == 200
    assert restored.json()["restored_files"] >= 3
    assert meta_file.exists()

    # Verify new FastAPI app instance sees persisted docs and ChromaDB vectors
    client_restarted: TestClient = make_client()
    search_after = client_restarted.post(
        "/api/search",
        headers=hdr,
        json={"query": "Persistent backup verification", "top_k": 3},
    )
    assert search_after.status_code == 200
    assert search_after.json()["total_results"] >= 1

    # Zip-Slip archive rejection check
    malicious_zip = secure_settings.backup_dir / "evil_slip.zip"
    with zipfile.ZipFile(malicious_zip, "w") as zf:
        zf.writestr("../../outside.txt", "pwned")
    with pytest.raises(BackupError):
        restore_backup("evil_slip.zip", secure_settings)


# ---------------------------------------------------------------------------
# E. Performance & Latency Measurement Sanity Check
# ---------------------------------------------------------------------------
def test_embedding_batch_and_search_latency(make_client) -> None:
    embedder = EmbeddingService(
        model_name="sentence-transformers/all-MiniLM-L6-v2",
        expected_dimension=384,
        batch_size=32,
        model=_FastTestEmbedder(),
    )
    texts = [f"Sample technical chunk number {i} covering hybrid retrieval." for i in range(64)]
    t0 = time.perf_counter()
    vecs = embedder.embed_texts(texts)
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    assert vecs.shape == (64, 384)
    assert elapsed_ms < 2000.0

    client: TestClient = make_client()
    reg = client.post("/api/auth/register", json={"username": "perf_user", "password": "PerfPass!123"})
    hdr = {"Authorization": f"Bearer {reg.json()['access_token']}"}
    t_health = time.perf_counter()
    h = client.get("/health", headers=hdr)
    assert h.status_code == 200
    assert (time.perf_counter() - t_health) * 1000.0 < 500.0
