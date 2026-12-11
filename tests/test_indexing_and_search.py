"""Automated tests for Phase 2 indexing pipeline, semantic search, and FastAPI endpoints."""

from __future__ import annotations

import hashlib
import io
from datetime import datetime, timezone
from pathlib import Path

import docx
import fitz
import numpy as np
import openpyxl
import pytest
from fastapi.testclient import TestClient

from app.config import Settings, get_settings
from app.ingestion.pipeline import load_document_record, process_single_file_bytes, save_document_record
from app.main import create_app, get_embedding_service_dep
from app.rag.embeddings import EmbeddingService
from app.rag.indexing_service import get_indexing_status, index_all_documents, index_document
from app.rag.retrieval_service import search_documents
from app.rag.vector_store import ChromaVectorStore
from app.schemas import StoredDocumentRecord, TextChunk


class _KeywordBasisModel:
    """
    Fast deterministic embedding model for unit/API tests.

    Maps domain keywords to distinct orthogonal subspaces plus a deterministic
    character-trigram projection so semantically similar texts yield small cosine distances.
    """

    KEYWORDS = (
        "supervised",
        "learning",
        "neural",
        "python",
        "fastapi",
        "student",
        "grade",
        "database",
        "vector",
        "finance",
    )

    def get_sentence_embedding_dimension(self) -> int:
        return 384

    def encode(
        self,
        sentences: list[str],
        batch_size: int = 32,
        normalize_embeddings: bool = True,
        convert_to_numpy: bool = True,
        show_progress_bar: bool = False,
    ) -> np.ndarray:
        vectors = np.zeros((len(sentences), 384), dtype=np.float32)
        for row_idx, text in enumerate(sentences):
            lower = text.lower()
            for kw_idx, kw in enumerate(self.KEYWORDS):
                if kw in lower:
                    vectors[row_idx, kw_idx] += 5.0
            # Fill deterministic residual dimensions from word hashes
            for token in lower.split():
                digest = int(hashlib.sha256(token.encode("utf-8")).hexdigest()[:8], 16)
                col = 32 + (digest % (384 - 32))
                vectors[row_idx, col] += 1.0
            if normalize_embeddings:
                norm = np.linalg.norm(vectors[row_idx])
                vectors[row_idx] = vectors[row_idx] / (norm if norm > 0 else 1.0)
        return vectors


def _make_pdf_bytes(text: str) -> bytes:
    doc = fitz.open()
    page = doc.new_page()
    page.insert_text((72, 72), text)
    data = doc.tobytes()
    doc.close()
    return data


def _make_docx_bytes(text: str) -> bytes:
    buf = io.BytesIO()
    document = docx.Document()
    document.add_paragraph(text)
    document.save(buf)
    return buf.getvalue()


def _make_xlsx_bytes(sheet_name: str, headers: list[str], rows: list[list[object]]) -> bytes:
    buf = io.BytesIO()
    wb = openpyxl.Workbook()
    ws = wb.active
    ws.title = sheet_name
    ws.append(headers)
    for row in rows:
        ws.append(row)
    wb.save(buf)
    wb.close()
    return buf.getvalue()


@pytest.fixture()
def phase2_settings(tmp_path: Path) -> Settings:
    settings = Settings(
        app_name="DocuMind AI Phase 2 Test",
        app_env="testing",
        upload_dir=tmp_path / "uploads",
        data_dir=tmp_path / "data",
        temp_dir=tmp_path / "data" / "tmp",
        chroma_db_dir=tmp_path / "chroma_db",
        chroma_collection_name="documind_phase2_test",
        chat_db_path=tmp_path / "chat_history.db",
        auth_db_path=tmp_path / "auth.db",
        backup_dir=tmp_path / "backups",
        auth_enabled=False,
        reranker_enabled=False,
        ocr_enabled=False,
        embedding_batch_size=8,
        default_top_k=5,
    )
    settings.ensure_directories()
    return settings


@pytest.fixture()
def fake_embedder() -> EmbeddingService:
    return EmbeddingService(
        model_name="sentence-transformers/all-MiniLM-L6-v2",
        expected_dimension=384,
        batch_size=8,
        model=_KeywordBasisModel(),
    )


@pytest.fixture()
def isolated_store(phase2_settings: Settings) -> ChromaVectorStore:
    return ChromaVectorStore(
        persist_directory=phase2_settings.chroma_db_dir,
        collection_name=phase2_settings.chroma_collection_name,
    )


@pytest.fixture()
def phase2_client(phase2_settings: Settings, fake_embedder: EmbeddingService) -> TestClient:
    app = create_app()
    app.dependency_overrides[get_settings] = lambda: phase2_settings
    app.dependency_overrides[get_embedding_service_dep] = lambda: fake_embedder
    with TestClient(app) as client:
        yield client
    app.dependency_overrides.clear()


# ---------------------------------------------------------------------------
# C. Indexing Service Tests
# ---------------------------------------------------------------------------
def test_single_and_multi_document_indexing_and_reindexing(
    phase2_settings: Settings,
    fake_embedder: EmbeddingService,
    isolated_store: ChromaVectorStore,
) -> None:
    res1 = process_single_file_bytes(
        b"Supervised learning uses labeled datasets to train predictive models.",
        "ml_guide.txt",
        ".txt",
        phase2_settings,
    )
    res2 = process_single_file_bytes(
        b"topic,notes\nPython,FastAPI powers high-performance REST APIs.\n",
        "python_notes.csv",
        ".csv",
        phase2_settings,
    )
    assert res1.document_id and res2.document_id

    batch_summary = index_all_documents(
        phase2_settings,
        embedding_service=fake_embedder,
        vector_store=isolated_store,
    )
    assert batch_summary.total_documents == 2
    assert batch_summary.indexed_documents == 2
    assert batch_summary.failed_documents == 0
    assert batch_summary.total_indexed_chunks >= 2

    # Re-index doc1 with modified chunk list (fewer chunks) and verify stale chunks are removed
    record = load_document_record(res1.document_id, phase2_settings)
    record.chunks = [
        TextChunk(
            chunk_id=f"{record.document_id}_chunk_0",
            document_id=record.document_id,
            document_name=record.document_name,
            file_type=record.file_type,
            chunk_index=0,
            chunk_text="Updated supervised learning summary chunk.",
        ),
        TextChunk(
            chunk_id=f"{record.document_id}_chunk_1",
            document_id=record.document_id,
            document_name=record.document_name,
            file_type=record.file_type,
            chunk_index=1,
            chunk_text="   ",  # Empty chunk should be skipped
        ),
    ]
    save_document_record(record, phase2_settings)

    reindex_res = index_document(
        res1.document_id,
        phase2_settings,
        embedding_service=fake_embedder,
        vector_store=isolated_store,
    )
    assert reindex_res.status == "indexed"
    assert reindex_res.indexed_chunk_count == 1
    assert reindex_res.skipped_empty_chunks == 1

    # Other document must remain untouched in ChromaDB
    assert len(isolated_store.get_document_chunks(res1.document_id)) == 1
    assert len(isolated_store.get_document_chunks(res2.document_id)) == 1

    status_summary = get_indexing_status(phase2_settings, vector_store=isolated_store)
    assert status_summary.indexed_documents == 2
    assert status_summary.total_indexed_chunks == 2


def test_partial_failure_handling_during_indexing(
    phase2_settings: Settings,
    fake_embedder: EmbeddingService,
    isolated_store: ChromaVectorStore,
) -> None:
    good = process_single_file_bytes(
        b"Vector databases store embeddings for semantic similarity search.",
        "vectors.txt",
        ".txt",
        phase2_settings,
    )
    assert good.document_id

    # Create a processed record whose chunks are all blank (should fail indexing cleanly)
    bad_id = "f" * 32
    bad_record = StoredDocumentRecord(
        document_id=bad_id,
        document_name="blank_chunks.txt",
        file_type="txt",
        file_size_bytes=10,
        uploaded_at=datetime.now(timezone.utc),
        status="processed",
        extraction_status="success",
        chunk_count=1,
        stored_filename=f"{bad_id}.txt",
        chunks=[
            TextChunk(
                chunk_id=f"{bad_id}_chunk_0",
                document_id=bad_id,
                document_name="blank_chunks.txt",
                file_type="txt",
                chunk_index=0,
                chunk_text="   ",
            )
        ],
    )
    save_document_record(bad_record, phase2_settings)

    summary = index_all_documents(
        phase2_settings,
        embedding_service=fake_embedder,
        vector_store=isolated_store,
    )
    assert summary.total_documents == 2
    assert summary.indexed_documents == 1
    assert summary.failed_documents == 1

    persisted_bad = load_document_record(bad_id, phase2_settings)
    assert persisted_bad.indexing_status == "failed"
    assert persisted_bad.indexing_error is not None


# ---------------------------------------------------------------------------
# D. Semantic Search Tests
# ---------------------------------------------------------------------------
def test_semantic_search_edge_cases_and_ranking(
    phase2_settings: Settings,
    fake_embedder: EmbeddingService,
    isolated_store: ChromaVectorStore,
) -> None:
    # Empty knowledge base
    empty_resp = search_documents(
        "What is supervised learning?",
        phase2_settings,
        embedding_service=fake_embedder,
        vector_store=isolated_store,
    )
    assert empty_resp.total_results == 0
    assert "No indexed documents" in (empty_resp.message or "")

    # Empty query rejected
    with pytest.raises(ValueError):
        search_documents(
            "   ",
            phase2_settings,
            embedding_service=fake_embedder,
            vector_store=isolated_store,
        )

    # Index 2 documents
    d1 = process_single_file_bytes(
        b"Supervised learning algorithms learn from labeled examples.",
        "ml.txt",
        ".txt",
        phase2_settings,
    )
    d2 = process_single_file_bytes(
        b"Python FastAPI makes building asynchronous APIs straightforward.",
        "python.txt",
        ".txt",
        phase2_settings,
    )
    index_all_documents(phase2_settings, embedding_service=fake_embedder, vector_store=isolated_store)

    # Multi-document search ranks ML first
    search_res = search_documents(
        "What is supervised learning?",
        phase2_settings,
        top_k=2,
        embedding_service=fake_embedder,
        vector_store=isolated_store,
    )
    assert search_res.total_results == 2
    assert search_res.results[0].document_id == d1.document_id
    assert search_res.results[0].cosine_distance <= search_res.results[1].cosine_distance

    # Document filter returns only target doc
    filtered_res = search_documents(
        "What is supervised learning?",
        phase2_settings,
        top_k=5,
        document_id=d2.document_id,
        embedding_service=fake_embedder,
        vector_store=isolated_store,
    )
    assert filtered_res.total_results == 1
    assert filtered_res.results[0].document_id == d2.document_id

    # Tight cosine distance cutoff yields no relevant results
    strict_res = search_documents(
        "unrelated quantum astrophysics topic",
        phase2_settings,
        max_cosine_distance=0.0001,
        embedding_service=fake_embedder,
        vector_store=isolated_store,
    )
    assert strict_res.total_results == 0
    assert "No relevant" in (strict_res.message or "")


# ---------------------------------------------------------------------------
# E. Phase 2 API Endpoint Tests
# ---------------------------------------------------------------------------
def test_phase2_api_workflow_all_five_formats_and_deletion(
    phase2_client: TestClient,
    phase2_settings: Settings,
) -> None:
    files = [
        ("files", ("Machine_Learning.pdf", _make_pdf_bytes("Supervised learning predicts labels from features."), "application/pdf")),
        ("files", ("Python_Notes.docx", _make_docx_bytes("Python decorators wrap functions cleanly."), "application/vnd.openxmlformats-officedocument.wordprocessingml.document")),
        ("files", ("AI_Research.txt", b"Vector databases accelerate neural retrieval pipelines.", "text/plain")),
        ("files", ("Student_Data.csv", b"student,grade\nAlice,95\nBob,88\n", "text/csv")),
        ("files", ("Deep_Learning.xlsx", _make_xlsx_bytes("Benchmarks", ["Model", "Score"], [["Transformer", 0.97]]), "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet")),
    ]
    upload_res = phase2_client.post("/api/documents/upload", files=files)
    assert upload_res.status_code == 201
    uploaded = {item["document_name"]: item["document_id"] for item in upload_res.json()["results"]}
    assert len(uploaded) == 5

    # Index one document
    ml_id = uploaded["Machine_Learning.pdf"]
    idx_one = phase2_client.post(f"/api/indexing/{ml_id}")
    assert idx_one.status_code == 200
    assert idx_one.json()["status"] == "indexed"
    assert idx_one.json()["indexed_chunk_count"] >= 1

    # Index all remaining documents
    idx_all = phase2_client.post("/api/indexing/all")
    assert idx_all.status_code == 200
    assert idx_all.json()["indexed_documents"] == 5
    assert idx_all.json()["failed_documents"] == 0

    # Indexing status & vector store stats
    status_res = phase2_client.get("/api/indexing/status")
    assert status_res.status_code == 200
    assert status_res.json()["indexed_documents"] == 5
    assert status_res.json()["total_indexed_chunks"] >= 5

    stats_res = phase2_client.get("/api/vector-store/stats")
    assert stats_res.status_code == 200
    assert stats_res.json()["total_indexed_documents"] == 5
    assert stats_res.json()["distance_metric"] == "cosine"
    assert stats_res.json()["embedding_dimension"] == 384

    # Search across all documents
    search_res = phase2_client.post(
        "/api/search",
        json={"query": "What is supervised learning?", "top_k": 3},
    )
    assert search_res.status_code == 200
    search_payload = search_res.json()
    assert search_payload["total_results"] == 3
    assert search_payload["results"][0]["document_name"] == "Machine_Learning.pdf"
    assert search_payload["results"][0]["page_number"] == 1

    # Search inside specific XLSX document preserves sheet_name
    xlsx_id = uploaded["Deep_Learning.xlsx"]
    xlsx_search = phase2_client.post(
        "/api/search",
        json={"query": "neural network score", "top_k": 3, "document_id": xlsx_id},
    )
    assert xlsx_search.status_code == 200
    assert xlsx_search.json()["total_results"] == 1
    assert xlsx_search.json()["results"][0]["sheet_name"] == "Benchmarks"

    # Retrieve stored chunks for one document directly from ChromaDB
    doc_chunks_res = phase2_client.get(f"/api/search/document/{ml_id}")
    assert doc_chunks_res.status_code == 200
    assert doc_chunks_res.json()["total_indexed_chunks"] >= 1

    # Delete vectors only for Python_Notes.docx
    py_id = uploaded["Python_Notes.docx"]
    del_idx_res = phase2_client.delete(f"/api/indexing/{py_id}")
    assert del_idx_res.status_code == 200
    assert del_idx_res.json()["deleted_chunks"] >= 1

    # Original document still exists in Phase 1 metadata
    assert phase2_client.get(f"/api/documents/{py_id}").status_code == 200

    # Full Phase 1 document deletion also removes vectors from ChromaDB
    del_doc_res = phase2_client.delete(f"/api/documents/{ml_id}")
    assert del_doc_res.status_code == 200
    assert phase2_client.get(f"/api/search/document/{ml_id}").status_code == 404

    # Remaining 3 indexed documents stay intact
    final_stats = phase2_client.get("/api/vector-store/stats").json()
    assert final_stats["total_indexed_documents"] == 3


def test_real_end_to_end_pipeline_with_local_minilm_model(phase2_settings: Settings) -> None:
    """Real end-to-end smoke test using sentence-transformers/all-MiniLM-L6-v2 and PersistentClient."""
    app = create_app()
    app.dependency_overrides[get_settings] = lambda: phase2_settings

    with TestClient(app) as client:
        files = [
            ("files", ("ml.txt", b"Supervised learning trains algorithms using labeled examples.", "text/plain")),
            ("files", ("cooking.txt", b"Italian pasta sauce simmers ripe tomatoes with basil and olive oil.", "text/plain")),
        ]
        up = client.post("/api/documents/upload", files=files)
        assert up.status_code == 201

        idx = client.post("/api/indexing/all")
        assert idx.status_code == 200
        assert idx.json()["indexed_documents"] == 2

        res = client.post("/api/search", json={"query": "How does supervised machine learning work?", "top_k": 2})
        assert res.status_code == 200
        hits = res.json()["results"]
        assert len(hits) == 2
        assert hits[0]["document_name"] == "ml.txt"
        assert hits[0]["cosine_distance"] < hits[1]["cosine_distance"]

    app.dependency_overrides.clear()
