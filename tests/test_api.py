"""End-to-end FastAPI endpoint tests for DocuMind AI Phase 1."""

from __future__ import annotations

import io
from pathlib import Path

import docx
import fitz
import openpyxl
import pytest
from fastapi.testclient import TestClient

from app.config import Settings, get_settings
from app.main import create_app


def _make_pdf_bytes(text: str = "Sample PDF content for API testing.") -> bytes:
    doc = fitz.open()
    page = doc.new_page()
    page.insert_text((72, 72), text)
    pdf_bytes = doc.tobytes()
    doc.close()
    return pdf_bytes


def _make_docx_bytes(text: str = "Sample DOCX paragraph for API testing.") -> bytes:
    buf = io.BytesIO()
    document = docx.Document()
    document.add_paragraph(text)
    document.save(buf)
    return buf.getvalue()


def _make_xlsx_bytes() -> bytes:
    buf = io.BytesIO()
    wb = openpyxl.Workbook()
    ws = wb.active
    ws.title = "DataSheet"
    ws.append(["Item", "Price"])
    ws.append(["Widget", 19.99])
    wb.save(buf)
    wb.close()
    return buf.getvalue()


@pytest.fixture()
def test_settings(tmp_path: Path) -> Settings:
    settings = Settings(
        app_name="DocuMind AI Test",
        app_env="testing",
        upload_dir=tmp_path / "uploads",
        data_dir=tmp_path / "data",
        temp_dir=tmp_path / "data" / "tmp",
        chroma_db_dir=tmp_path / "chroma_db",
        chroma_collection_name="documind_api_test",
        chat_db_path=tmp_path / "chat_history.db",
        auth_db_path=tmp_path / "auth.db",
        backup_dir=tmp_path / "backups",
        auth_enabled=False,
        reranker_enabled=False,
        ocr_enabled=False,
        max_upload_size_mb=1,  # 1 MB limit for fast oversized upload test
        chunk_size=1000,
        chunk_overlap=150,
    )
    settings.ensure_directories()
    return settings


@pytest.fixture()
def client(test_settings: Settings) -> TestClient:
    app = create_app()
    app.dependency_overrides[get_settings] = lambda: test_settings
    with TestClient(app) as test_client:
        yield test_client
    app.dependency_overrides.clear()


def test_health_endpoint(client: TestClient) -> None:
    response = client.get("/health")
    assert response.status_code == 200
    payload = response.json()
    assert payload["status"] == "healthy"
    assert payload["chunk_size"] == 1000
    assert payload["chunk_overlap"] == 150
    assert set(payload["supported_formats"]) == {"PDF", "DOCX", "TXT", "CSV", "XLSX"}


def test_dashboard_endpoint(client: TestClient) -> None:
    response = client.get("/")
    assert response.status_code == 200
    assert "DocuMind AI" in response.text


def test_successful_single_upload_and_crud_lifecycle(
    client: TestClient,
    test_settings: Settings,
) -> None:
    upload_res = client.post(
        "/api/documents/upload",
        files=[("files", ("../../notes.txt", b"Hello DocuMind AI! " * 30, "text/plain"))],
    )
    assert upload_res.status_code == 201
    upload_data = upload_res.json()
    assert upload_data["succeeded_count"] == 1
    assert upload_data["failed_count"] == 0

    item = upload_data["results"][0]
    # Path traversal stripped while preserving clean filename
    assert item["document_name"] == "notes.txt"
    assert item["status"] == "processed"
    assert item["chunk_count"] >= 1
    doc_id = item["document_id"]
    assert doc_id

    # Original file must exist safely inside uploads/
    stored_files = list(test_settings.upload_dir.iterdir())
    assert len(stored_files) == 1
    assert stored_files[0].name == f"{doc_id}.txt"

    # List documents
    list_res = client.get("/api/documents")
    assert list_res.status_code == 200
    list_data = list_res.json()
    assert list_data["total_documents"] == 1
    assert list_data["documents"][0]["document_id"] == doc_id
    # Ensure no filesystem paths leak in API responses
    assert str(test_settings.upload_dir) not in list_res.text

    # Document details
    detail_res = client.get(f"/api/documents/{doc_id}")
    assert detail_res.status_code == 200
    detail_data = detail_res.json()
    assert detail_data["document_name"] == "notes.txt"
    assert "Hello DocuMind AI!" in detail_data["extracted_text"]

    # Chunk retrieval
    chunks_res = client.get(f"/api/documents/{doc_id}/chunks")
    assert chunks_res.status_code == 200
    chunks_data = chunks_res.json()
    assert chunks_data["total_chunks"] == item["chunk_count"]
    assert chunks_data["chunks"][0]["document_id"] == doc_id
    assert chunks_data["chunks"][0]["document_name"] == "notes.txt"

    # Document deletion removes original file and metadata
    delete_res = client.delete(f"/api/documents/{doc_id}")
    assert delete_res.status_code == 200
    assert list(test_settings.upload_dir.iterdir()) == []
    assert list(test_settings.documents_data_dir.iterdir()) == []

    # Subsequent lookup returns 404
    assert client.get(f"/api/documents/{doc_id}").status_code == 404


def test_multiple_document_upload_all_five_formats_and_partial_failure(
    client: TestClient,
) -> None:
    files = [
        ("files", ("doc.pdf", _make_pdf_bytes(), "application/pdf")),
        ("files", ("doc.docx", _make_docx_bytes(), "application/vnd.openxmlformats-officedocument.wordprocessingml.document")),
        ("files", ("doc.txt", b"Plain text sample content.", "text/plain")),
        ("files", ("doc.csv", b"col1,col2\nval1,val2\n", "text/csv")),
        ("files", ("doc.xlsx", _make_xlsx_bytes(), "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet")),
        ("files", ("bad.exe", b"MZ-invalid", "application/octet-stream")),
    ]

    res = client.post("/api/documents/upload", files=files)
    assert res.status_code == 200
    data = res.json()
    assert data["total_files"] == 6
    assert data["succeeded_count"] == 5
    assert data["failed_count"] == 1

    by_name = {r["document_name"]: r for r in data["results"]}
    for valid_name in ("doc.pdf", "doc.docx", "doc.txt", "doc.csv", "doc.xlsx"):
        assert by_name[valid_name]["status"] == "processed"
        assert by_name[valid_name]["chunk_count"] >= 1

    assert by_name["bad.exe"]["status"] == "failed"
    assert "Unsupported" in by_name["bad.exe"]["error_message"]


def test_unsupported_format_and_empty_file_rejected(client: TestClient) -> None:
    res_unsupported = client.post(
        "/api/documents/upload",
        files=[("files", ("script.py", b"print('hi')", "text/x-python"))],
    )
    assert res_unsupported.status_code == 400
    assert res_unsupported.json()["failed_count"] == 1

    res_empty = client.post(
        "/api/documents/upload",
        files=[("files", ("empty.txt", b"", "text/plain"))],
    )
    assert res_empty.status_code == 400
    assert "empty" in res_empty.json()["results"][0]["error_message"].lower()


def test_oversized_file_rejected_before_saving(
    client: TestClient,
    test_settings: Settings,
) -> None:
    oversized_bytes = b"A" * (test_settings.max_upload_size_bytes + 1024)
    res = client.post(
        "/api/documents/upload",
        files=[("files", ("huge.txt", oversized_bytes, "text/plain"))],
    )
    assert res.status_code == 413
    assert res.json()["failed_count"] == 1
    assert list(test_settings.upload_dir.iterdir()) == []


def test_invalid_and_missing_document_id_handling(client: TestClient) -> None:
    assert client.get("/api/documents/not-a-valid-id").status_code == 400
    assert client.get("/api/documents/00000000000000000000000000000000").status_code == 404
    assert client.get("/api/documents/00000000000000000000000000000000/chunks").status_code == 404
    assert client.delete("/api/documents/00000000000000000000000000000000").status_code == 404


def test_duplicate_filenames_stored_without_collision(
    client: TestClient,
    test_settings: Settings,
) -> None:
    first = client.post(
        "/api/documents/upload",
        files=[("files", ("report.txt", b"First version content.", "text/plain"))],
    )
    second = client.post(
        "/api/documents/upload",
        files=[("files", ("report.txt", b"Second version content.", "text/plain"))],
    )
    assert first.status_code == 201
    assert second.status_code == 201

    id1 = first.json()["results"][0]["document_id"]
    id2 = second.json()["results"][0]["document_id"]
    assert id1 != id2

    stored_names = {p.name for p in test_settings.upload_dir.iterdir()}
    assert stored_names == {f"{id1}.txt", f"{id2}.txt"}

    list_data = client.get("/api/documents").json()
    assert list_data["total_documents"] == 2
    assert {d["document_name"] for d in list_data["documents"]} == {"report.txt"}

    # Deleting the first leaves the second intact
    assert client.delete(f"/api/documents/{id1}").status_code == 200
    assert client.get(f"/api/documents/{id2}").status_code == 200


def test_scanned_corrupted_and_spoofed_files_handled_gracefully(
    client: TestClient,
    test_settings: Settings,
) -> None:
    # Scanned image-only PDF
    doc = fitz.open()
    page = doc.new_page()
    pix = fitz.Pixmap(fitz.csRGB, fitz.IRect(0, 0, 40, 40), 0)
    pix.clear_with(255)
    page.insert_image(fitz.Rect(10, 10, 60, 60), pixmap=pix)
    scanned_bytes = doc.tobytes()
    doc.close()

    res_scanned = client.post(
        "/api/documents/upload",
        files=[("files", ("scan.pdf", scanned_bytes, "application/pdf"))],
    )
    assert res_scanned.status_code == 201
    scanned_item = res_scanned.json()["results"][0]
    assert scanned_item["status"] == "ocr_required"
    assert "OCR" in (scanned_item["error_message"] or "")

    # Spoofed PDF content
    res_spoofed = client.post(
        "/api/documents/upload",
        files=[("files", ("fake.pdf", b"not actually a pdf", "application/pdf"))],
    )
    assert res_spoofed.status_code == 400
    assert res_spoofed.json()["results"][0]["status"] == "failed"

    # Password-protected PDF
    pdoc = fitz.open()
    ppage = pdoc.new_page()
    ppage.insert_text((72, 72), "Secret")
    protected_bytes = pdoc.tobytes(
        encryption=fitz.PDF_ENCRYPT_AES_256,
        owner_pw="owner",
        user_pw="user",
    )
    pdoc.close()

    res_protected = client.post(
        "/api/documents/upload",
        files=[("files", ("locked.pdf", protected_bytes, "application/pdf"))],
    )
    assert res_protected.status_code == 400
    assert "password" in (res_protected.json()["results"][0]["error_message"] or "").lower()

    # Only the scanned PDF should remain stored (failed uploads cleaned up)
    stored = list(test_settings.upload_dir.iterdir())
    assert len(stored) == 1
    assert stored[0].name == f"{scanned_item['document_id']}.pdf"
