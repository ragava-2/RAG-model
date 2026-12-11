"""Automated tests for Phase 4 frontend assets, settings API, and conversation rename/preview."""

from __future__ import annotations

from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from app.config import Settings, get_settings
from app.main import create_app


@pytest.fixture()
def phase4_settings(tmp_path: Path) -> Settings:
    settings = Settings(
        app_name="DocuMind AI Phase 4 Test",
        app_env="testing",
        upload_dir=tmp_path / "uploads",
        data_dir=tmp_path / "data",
        temp_dir=tmp_path / "data" / "tmp",
        chroma_db_dir=tmp_path / "chroma_db",
        chroma_collection_name="documind_phase4_test",
        chat_db_path=tmp_path / "data" / "chat_history.db",
        auth_db_path=tmp_path / "data" / "auth.db",
        backup_dir=tmp_path / "backups",
        auth_enabled=False,
        reranker_enabled=False,
        ocr_enabled=False,
        groq_api_key="gsk_secret_value_should_never_leak",
        groq_model="openai/gpt-oss-120b",
    )
    settings.ensure_directories()
    return settings


@pytest.fixture()
def client(phase4_settings: Settings) -> TestClient:
    app = create_app()
    app.dependency_overrides[get_settings] = lambda: phase4_settings
    with TestClient(app) as test_client:
        yield test_client
    app.dependency_overrides.clear()


def test_dashboard_html_and_modular_static_assets_served(client: TestClient) -> None:
    root = client.get("/")
    assert root.status_code == 200
    assert "DocuMind AI" in root.text
    assert "/static/js/app.js" in root.text

    static_paths = [
        "/static/css/style.css",
        "/static/css/components.css",
        "/static/css/responsive.css",
        "/static/js/app.js",
        "/static/js/api.js",
        "/static/js/utils.js",
        "/static/js/dashboard.js",
        "/static/js/documents.js",
        "/static/js/indexing.js",
        "/static/js/search.js",
        "/static/js/chat.js",
        "/static/js/history.js",
        "/static/js/settings.js",
    ]
    for path in static_paths:
        res = client.get(path)
        assert res.status_code == 200, f"Failed serving {path}"
        if path.endswith(".js"):
            assert "javascript" in res.headers["content-type"].lower()
        elif path.endswith(".css"):
            assert "text/css" in res.headers["content-type"].lower()


def test_public_settings_get_and_safe_runtime_update(client: TestClient) -> None:
    res = client.get("/api/settings")
    assert res.status_code == 200
    data = res.json()
    assert data["app_name"] == "DocuMind AI Phase 4 Test"
    assert data["groq_configured"] is True
    assert data["embedding_dimension"] == 384
    # Must never leak secret key or server paths
    assert "gsk_secret" not in res.text
    assert "upload_dir" not in data

    patch_res = client.patch(
        "/api/settings",
        json={
            "rag_top_k": 8,
            "rag_similarity_threshold": 0.9,
            "groq_temperature": 0.1,
            "groq_max_tokens": 1536,
        },
    )
    assert patch_res.status_code == 200
    updated = patch_res.json()
    assert updated["rag_top_k"] == 8
    assert updated["rag_similarity_threshold"] == 0.9
    assert updated["groq_temperature"] == 0.1
    assert updated["groq_max_tokens"] == 1536

    # Invalid settings rejected
    bad_res = client.patch("/api/settings", json={"rag_top_k": 0})
    assert bad_res.status_code == 422


def test_conversation_rename_and_preview(client: TestClient) -> None:
    created = client.post("/api/chat/new").json()
    conv_id = created["conversation_id"]

    renamed = client.patch(
        f"/api/chat/conversations/{conv_id}",
        json={"title": "Machine Learning Study Notes"},
    )
    assert renamed.status_code == 200
    assert renamed.json()["title"] == "Machine Learning Study Notes"

    convs = client.get("/api/chat/conversations").json()
    assert convs["conversations"][0]["title"] == "Machine Learning Study Notes"
    assert convs["conversations"][0]["last_message_preview"] is None

    # Invalid title rejected
    assert (
        client.patch(f"/api/chat/conversations/{conv_id}", json={"title": "   "}).status_code
        == 400
    )
