"""Phase 5 automated tests for Hybrid Search, Reranking, Query Transformation, Verification, and Scanned PDF OCR."""

from __future__ import annotations

import io
from pathlib import Path

import fitz
import numpy as np
import pytest

from app.config import Settings
from app.ingestion.document_loader import _load_pdf, load_document
from app.ingestion.ocr import resolve_tesseract_cmd
from app.ingestion.pipeline import process_single_file_bytes
from app.rag.bm25_store import BM25KeywordSearcher, tokenize_text
from app.rag.context_builder import build_context
from app.rag.embeddings import EmbeddingService
from app.rag.hybrid_retriever import hybrid_retrieve, reciprocal_rank_fusion
from app.rag.indexing_service import index_all_documents
from app.rag.query_transformer import normalize_query, transform_query
from app.rag.reranker import CrossEncoderReranker
from app.rag.vector_store import ChromaVectorStore
from app.rag.verifier import verify_answer
from app.schemas import SearchResultItem, SourceCitation


class _KeywordBasisModel:
    """Deterministic lightweight embedding model for fast unit tests."""

    _TERMS = [
        "supervised",
        "learning",
        "python",
        "fastapi",
        "rag",
        "chromadb",
        "bm25",
        "reranker",
        "ocr",
        "transformer",
    ]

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
            lowered = (text or "").lower()
            for idx, term in enumerate(self._TERMS):
                if term in lowered:
                    vec[idx] = 1.0
            if np.linalg.norm(vec) == 0:
                vec[383] = 1.0
            if normalize_embeddings:
                norm = float(np.linalg.norm(vec))
                if norm > 0:
                    vec = vec / norm
            rows.append(vec)
        return np.vstack(rows)


class _StubCrossEncoder:
    """Deterministic stub CrossEncoder favoring exact keyword overlap."""

    def predict(self, pairs, batch_size: int = 16, show_progress_bar: bool = False):
        scores = []
        for q, doc_text in pairs:
            q_words = set(q.lower().split())
            d_words = set(doc_text.lower().split())
            scores.append(float(len(q_words & d_words)) + (0.5 if "exact_marker" in doc_text.lower() else 0.0))
        return scores


class _FailingCrossEncoder:
    def predict(self, pairs, batch_size: int = 16, show_progress_bar: bool = False):
        raise RuntimeError("Simulated reranker runtime failure")


def _make_text_pdf(pages: list[str]) -> bytes:
    doc = fitz.open()
    for text in pages:
        page = doc.new_page()
        page.insert_text((72, 72), text)
    raw = doc.tobytes()
    doc.close()
    return raw


def _make_scanned_image_pdf(page_count: int = 1) -> bytes:
    """Create a PDF containing an image rectangle and zero extractable text layer."""
    from PIL import Image, ImageDraw

    doc = fitz.open()
    for i in range(page_count):
        img = Image.new("RGB", (400, 120), color="white")
        draw = ImageDraw.Draw(img)
        draw.text((20, 40), f"Scanned Invoice Page {i + 1}", fill="black")
        buf = io.BytesIO()
        img.save(buf, format="PNG")
        img.close()

        page = doc.new_page(width=400, height=120)
        page.insert_image(fitz.Rect(0, 0, 400, 120), stream=buf.getvalue())
    raw = doc.tobytes()
    doc.close()
    return raw


@pytest.fixture()
def phase5_rag_settings(tmp_path: Path) -> Settings:
    settings = Settings(
        app_name="DocuMind AI Phase 5 Test",
        app_env="testing",
        upload_dir=tmp_path / "uploads",
        data_dir=tmp_path / "data",
        temp_dir=tmp_path / "data" / "tmp",
        chroma_db_dir=tmp_path / "chroma_db",
        chroma_collection_name="documind_phase5_rag_test",
        chat_db_path=tmp_path / "data" / "chat_history.db",
        auth_db_path=tmp_path / "data" / "auth.db",
        backup_dir=tmp_path / "backups",
        auth_enabled=False,
        hybrid_search_enabled=True,
        reranker_enabled=True,
        ocr_enabled=True,
    )
    settings.ensure_directories()
    return settings


# ---------------------------------------------------------------------------
# A. Hybrid Search, RRF, Reranking, Query Transformation & Verification
# ---------------------------------------------------------------------------
def test_bm25_stopword_filtering_and_hybrid_rrf_deduplication(
    phase5_rag_settings: Settings,
) -> None:
    tokens = tokenize_text("What is the supervised learning pipeline in Python?")
    assert "what" not in tokens
    assert "is" not in tokens
    assert "supervised" in tokens
    assert "python" in tokens

    embedder = EmbeddingService(
        model_name="sentence-transformers/all-MiniLM-L6-v2",
        expected_dimension=384,
        batch_size=8,
        model=_KeywordBasisModel(),
    )
    store = ChromaVectorStore(
        persist_directory=phase5_rag_settings.chroma_db_dir,
        collection_name=phase5_rag_settings.chroma_collection_name,
    )

    doc_a = process_single_file_bytes(
        b"Supervised learning uses labeled datasets to train classifiers. Code ID: ERR-7788.",
        "ml_guide.txt",
        ".txt",
        phase5_rag_settings,
    )
    doc_b = process_single_file_bytes(
        b"FastAPI integrates Python endpoints cleanly with ChromaDB vector search.",
        "api_notes.txt",
        ".txt",
        phase5_rag_settings,
    )
    index_all_documents(phase5_rag_settings, embedding_service=embedder, vector_store=store)

    # BM25 exact keyword match rescues rare code identifier ERR-7788 even when vector terms differ
    bm25_hits = BM25KeywordSearcher().search("ERR-7788", phase5_rag_settings, top_k=5)
    assert len(bm25_hits) == 1
    assert bm25_hits[0]["document_id"] == doc_a.document_id

    # RRF fuses dense + BM25 and removes duplicate chunk IDs
    fused = hybrid_retrieve(
        query="supervised learning ERR-7788",
        settings=phase5_rag_settings,
        dense_top_k=5,
        bm25_top_k=5,
        final_top_k=5,
        embedding_service=embedder,
        vector_store=store,
    )
    chunk_ids = [item.chunk_id for item in fused]
    assert len(chunk_ids) == len(set(chunk_ids))
    assert fused[0].document_id == doc_a.document_id
    assert fused[0].rrf_score is not None and fused[0].bm25_score is not None

    # Document filtering works across both dense and BM25 branches
    filtered = hybrid_retrieve(
        query="supervised learning ERR-7788",
        settings=phase5_rag_settings,
        document_ids=[doc_b.document_id],
        embedding_service=embedder,
        vector_store=store,
    )
    assert all(item.document_id == doc_b.document_id for item in filtered)


def test_reciprocal_rank_fusion_combines_ranks_fairly() -> None:
    dense = [
        {"chunk_id": "c1", "document_id": "d1", "document_name": "a.txt", "file_type": "txt", "chunk_index": 0, "chunk_text": "alpha", "cosine_distance": 0.1},
        {"chunk_id": "c2", "document_id": "d1", "document_name": "a.txt", "file_type": "txt", "chunk_index": 1, "chunk_text": "beta", "cosine_distance": 0.2},
    ]
    bm25 = [
        {"chunk_id": "c2", "document_id": "d1", "document_name": "a.txt", "file_type": "txt", "chunk_index": 1, "chunk_text": "beta", "bm25_score": 4.2},
        {"chunk_id": "c3", "document_id": "d2", "document_name": "b.txt", "file_type": "txt", "chunk_index": 0, "chunk_text": "gamma", "bm25_score": 2.1},
    ]
    merged = reciprocal_rank_fusion(dense, bm25, dense_weight=0.6, bm25_weight=0.4, rrf_k=60, final_top_k=5)
    assert [m.chunk_id for m in merged] == ["c2", "c1", "c3"]
    assert merged[0].cosine_distance == pytest.approx(0.2)
    assert merged[0].bm25_score == pytest.approx(4.2)


def test_cross_encoder_reranker_stub_fallback_and_real_smoke() -> None:
    candidates = [
        SearchResultItem(
            chunk_id="c1",
            document_id="d1",
            document_name="doc1.txt",
            file_type="txt",
            chunk_index=0,
            chunk_text="General overview of fruit orchards.",
            cosine_distance=0.25,
        ),
        SearchResultItem(
            chunk_id="c2",
            document_id="d1",
            document_name="doc1.txt",
            file_type="txt",
            chunk_index=1,
            chunk_text="Supervised learning trains models on labeled datasets exact_marker.",
            cosine_distance=0.4,
        ),
    ]

    reranker = CrossEncoderReranker(model=_StubCrossEncoder())
    ranked, was_reranked = reranker.rerank("supervised learning labeled datasets", candidates, top_k=2)
    assert was_reranked is True
    assert ranked[0].chunk_id == "c2"
    assert ranked[0].reranker_score is not None

    # Graceful fallback when cross-encoder fails
    failing = CrossEncoderReranker(model=_FailingCrossEncoder())
    fallback_items, fallback_flag = failing.rerank("supervised learning", candidates, top_k=2)
    assert fallback_flag is False
    assert [i.chunk_id for i in fallback_items] == ["c1", "c2"]

    # Real local CrossEncoder smoke test
    real_reranker = CrossEncoderReranker(
        model_name="cross-encoder/ms-marco-MiniLM-L-6-v2",
        batch_size=8,
        device="cpu",
        enable_cuda=False,
    )
    real_ranked, real_flag = real_reranker.rerank(
        "How does supervised learning train models?",
        candidates,
        top_k=2,
    )
    assert real_flag is True
    assert real_ranked[0].chunk_id == "c2"


def test_query_transformation_context_compression_and_answer_verification(
    phase5_rag_settings: Settings,
) -> None:
    assert normalize_query("  What   is\t\tRAG?  ") == "What is RAG?"

    history = [
        {"role": "user", "content": "What is supervised learning?"},
        {"role": "assistant", "content": "Supervised learning uses labeled training data."},
    ]
    transformed = transform_query("Give me its advantages.", history, phase5_rag_settings)
    assert transformed.original_query == "Give me its advantages."
    assert transformed.was_rewritten is True
    assert "What is supervised learning?" in transformed.search_queries[0]

    # Sentence-boundary preservation when truncating long chunks
    long_text = (
        "Sentence one explains hybrid retrieval clearly. "
        "Sentence two covers Reciprocal Rank Fusion cleanly. "
        + ("Extra filler details " * 40)
    )
    chunk_item = SearchResultItem(
        chunk_id="chunk_a",
        document_id="doc_a",
        document_name="hybrid.pdf",
        file_type="pdf",
        chunk_index=0,
        page_number=2,
        chunk_text=long_text,
        cosine_distance=0.12,
    )
    built = build_context([chunk_item], max_context_chars=260)
    assert built.used_chunks == 1
    assert "Page: 2" in built.context_text
    assert built.context_text.endswith(".") or "..." in built.context_text

    # Answer verification passes for valid citations and flags forged citations
    valid_cite = SourceCitation(
        document_id="doc_a",
        document_name="hybrid.pdf",
        chunk_id="chunk_a",
        chunk_index=0,
        page_number=2,
    )
    ok_check = verify_answer("Hybrid retrieval combines search results.", [valid_cite], [chunk_item])
    assert ok_check.verified is True
    assert ok_check.citation_match_rate == 1.0

    forged_cite = SourceCitation(
        document_id="doc_a",
        document_name="hybrid.pdf",
        chunk_id="nonexistent_chunk",
        chunk_index=99,
        page_number=99,
    )
    bad_check = verify_answer("Hybrid retrieval combines search results.", [forged_cite], [chunk_item])
    assert bad_check.verified is False
    assert bad_check.citation_match_rate == 0.0


# ---------------------------------------------------------------------------
# B. Scanned PDF OCR Tests
# ---------------------------------------------------------------------------
def test_ocr_scanned_pdf_mocked_and_text_pdf_skips_ocr(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    text_pdf = tmp_path / "text_based.pdf"
    text_pdf.write_bytes(_make_text_pdf(["Sufficient selectable text on page one for PyMuPDF extraction."]))

    ocr_calls: list[int] = []

    def _fake_ocr(page, languages="eng", dpi=200, configured_cmd=None):
        ocr_calls.append(page.number + 1)
        return "OCR extracted invoice total $420 from scanned image."

    monkeypatch.setattr("app.ingestion.document_loader.ocr_pdf_page", _fake_ocr)

    # Text-based PDF must NOT invoke OCR unnecessarily
    text_res = _load_pdf(
        text_pdf,
        "doc_txt_pdf",
        "text_based.pdf",
        ocr_enabled=True,
        ocr_min_text_chars=20,
    )
    assert text_res[0].extraction_status == "success"
    assert ocr_calls == []

    # Scanned image-only PDF DOES invoke OCR and preserves page numbers
    scanned_pdf = tmp_path / "scanned.pdf"
    scanned_pdf.write_bytes(_make_scanned_image_pdf(page_count=2))
    scanned_res = load_document(
        scanned_pdf,
        "doc_scan_pdf",
        "scanned.pdf",
        ocr_enabled=True,
        ocr_min_text_chars=25,
    )
    assert len(scanned_res) == 2
    assert scanned_res[0].page_number == 1
    assert scanned_res[1].page_number == 2
    assert ocr_calls == [1, 2]
    assert scanned_res[0].extraction_status == "success"
    assert "420" in scanned_res[0].extracted_text


def test_ocr_disabled_missing_tesseract_and_unreadable_page(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from app.ingestion.ocr import OCRUnavailableError

    scanned_pdf = tmp_path / "scanned_only.pdf"
    scanned_pdf.write_bytes(_make_scanned_image_pdf(page_count=1))

    # 1. OCR disabled -> reports no extractable text cleanly
    disabled_res = _load_pdf(
        scanned_pdf,
        "doc_scan_off",
        "scanned_only.pdf",
        ocr_enabled=False,
    )
    assert disabled_res[0].extraction_status == "ocr_required"
    assert "OCR is disabled" in (disabled_res[0].error_message or "")

    # 2. Missing Tesseract binary -> reports clear local installation guidance
    monkeypatch.setattr("app.ingestion.ocr.shutil.which", lambda _: None)
    assert resolve_tesseract_cmd(str(tmp_path / "missing_tesseract.exe")) in (
        None,
        r"C:\Program Files\Tesseract-OCR\tesseract.exe",
        r"C:\Program Files (x86)\Tesseract-OCR\tesseract.exe",
    )

    def _raise_missing(*args, **kwargs):
        raise OCRUnavailableError("Tesseract OCR is not installed.")

    monkeypatch.setattr("app.ingestion.document_loader.ocr_pdf_page", _raise_missing)
    missing_res = _load_pdf(scanned_pdf, "doc_no_tess", "scanned_only.pdf", ocr_enabled=True)
    assert missing_res[0].extraction_status == "ocr_required"
    assert "Tesseract OCR is not installed" in (missing_res[0].error_message or "")

    # 3. Unreadable / failing OCR page does not crash extraction
    def _raise_corrupt_ocr(*args, **kwargs):
        raise ValueError("Unreadable raster buffer")

    monkeypatch.setattr("app.ingestion.document_loader.ocr_pdf_page", _raise_corrupt_ocr)
    unreadable_res = _load_pdf(scanned_pdf, "doc_bad_ocr", "scanned_only.pdf", ocr_enabled=True)
    assert unreadable_res[0].extraction_status == "ocr_required"
    assert unreadable_res[0].error_message is not None
