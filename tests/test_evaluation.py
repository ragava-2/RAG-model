"""Phase 5 automated tests for the RAG Evaluation Framework & Metrics."""

from __future__ import annotations

import io
from pathlib import Path

import docx
import fitz
import numpy as np
import openpyxl
import pytest

from app.config import Settings
from app.evaluation.answer_metrics import (
    compute_answer_relevance,
    compute_citation_correctness,
    compute_context_relevance,
    compute_faithfulness,
    evaluate_no_answer,
)
from app.evaluation.dataset import DEFAULT_EVAL_DOCUMENTS, build_default_eval_dataset, load_eval_dataset, save_eval_dataset
from app.evaluation.evaluator import evaluate_rag_system
from app.evaluation.retrieval_metrics import (
    hit_rate_at_k,
    ndcg_at_k,
    precision_at_k,
    recall_at_k,
    reciprocal_rank,
)
from app.ingestion.pipeline import process_single_file_bytes
from app.rag.chat_memory import ChatMemoryStore
from app.rag.embeddings import EmbeddingService
from app.rag.indexing_service import index_all_documents
from app.rag.vector_store import ChromaVectorStore
from app.schemas import SourceCitation


class _EvalKeywordEmbeddingModel:
    _VOCAB = [
        "supervised",
        "learning",
        "advantages",
        "python",
        "libraries",
        "rag",
        "bm25",
        "dense",
        "alice",
        "grade",
        "transformer",
        "architecture",
        "example",
        "spam",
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
            for idx, term in enumerate(self._VOCAB):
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


class _DeterministicEvalLLM:
    is_configured = True
    model = "mock-eval-model"

    def generate_answer(self, system_prompt: str, user_prompt: str, history_messages=None, temperature=None, max_tokens=None) -> str:
        if "supervised learning" in user_prompt.lower():
            return "Supervised learning trains models on labeled input-output pairs, offering measurable accuracy and clear evaluation benchmarks, such as spam filtering."
        if "python" in user_prompt.lower() and "rag" in user_prompt.lower():
            return "Python provides ML libraries and FastAPI REST APIs while RAG combines dense vector search, BM25 keyword matching, and reranking."
        if "python" in user_prompt.lower():
            return "Python is widely adopted because of scikit-learn, NumPy, pandas, and PyTorch."
        if "alice" in user_prompt.lower():
            return "Alice received a grade of 96 in Machine Learning."
        if "transformer" in user_prompt.lower():
            return "Transformer achieves a score of 0.97 for self-attention sequence modeling in NLP and RAG."
        return "RAG combines dense vector search with BM25 matching and cross-encoder reranking."


def _build_doc_bytes(spec: dict) -> tuple[bytes, str]:
    ftype = str(spec["file_type"])
    if ftype == "pdf":
        d = fitz.open()
        for page_text in spec["pages"]:
            p = d.new_page()
            p.insert_text((72, 72), str(page_text))
        raw = d.tobytes()
        d.close()
        return raw, ".pdf"
    if ftype == "docx":
        buf = io.BytesIO()
        d = docx.Document()
        for p in spec["paragraphs"]:
            d.add_paragraph(str(p))
        d.save(buf)
        return buf.getvalue(), ".docx"
    if ftype == "xlsx":
        buf = io.BytesIO()
        wb = openpyxl.Workbook()
        first = True
        for sheet_name, rows in spec["sheets"].items():
            ws = wb.active if first else wb.create_sheet(sheet_name)
            ws.title = sheet_name
            first = False
            for r in rows:
                ws.append(list(r))
        wb.save(buf)
        wb.close()
        return buf.getvalue(), ".xlsx"
    return str(spec["text"]).encode("utf-8"), f".{ftype}"


def test_retrieval_metrics_calculations() -> None:
    retrieved = ["d1", "d2", "d3", "d4", "d5"]
    relevant = ["d2", "d4"]

    assert precision_at_k(retrieved, relevant, k=4) == pytest.approx(0.5)
    assert recall_at_k(retrieved, relevant, k=4) == pytest.approx(1.0)
    assert reciprocal_rank(retrieved, relevant) == pytest.approx(0.5)
    assert hit_rate_at_k(retrieved, relevant, k=2) == 1.0
    assert hit_rate_at_k(["x", "y"], relevant, k=2) == 0.0

    perfect_ndcg = ndcg_at_k(["d2", "d4", "d5"], relevant, k=3)
    assert perfect_ndcg == pytest.approx(1.0)
    imperfect_ndcg = ndcg_at_k(["x", "d2", "d4"], relevant, k=3)
    assert 0.0 < imperfect_ndcg < 1.0


def test_answer_citation_and_no_answer_metrics() -> None:
    cites = [
        SourceCitation(
            document_id="doc1",
            document_name="Machine_Learning.pdf",
            chunk_id="c1",
            chunk_index=0,
            page_number=2,
        )
    ]
    assert compute_citation_correctness(cites, ["Machine_Learning.pdf"], ["c1"], expected_page_number=2) == pytest.approx(1.0)
    assert compute_citation_correctness(cites, ["Other.pdf"], ["c1"], expected_page_number=2) == pytest.approx(0.5)
    assert compute_citation_correctness([], ["Machine_Learning.pdf"], ["c1"]) == 0.0

    rel = compute_answer_relevance(
        "What is supervised learning?",
        "Supervised learning uses labeled data for training.",
        "Supervised learning uses labeled input-output pairs.",
    )
    assert rel > 0.4

    faith = compute_faithfulness(
        "Supervised learning trains models on labeled data.",
        ["Supervised learning trains models on labeled input-output pairs."],
    )
    assert faith > 0.7

    ctx_rel = compute_context_relevance(
        "What is supervised learning?",
        ["Supervised learning trains models on labeled data."],
    )
    assert ctx_rel == pytest.approx(1.0)

    assert evaluate_no_answer(answerable=False, generated_status="no_answer") is True
    assert evaluate_no_answer(answerable=False, generated_status="success") is False


def test_dataset_roundtrip_and_full_rag_evaluation_report(tmp_path: Path) -> None:
    cases = build_default_eval_dataset()
    dataset_path = tmp_path / "eval_dataset.json"
    save_eval_dataset(cases, dataset_path)
    loaded = load_eval_dataset(dataset_path)
    assert len(loaded) == len(cases)
    assert loaded[0].case_id == cases[0].case_id

    settings = Settings(
        app_name="DocuMind AI Eval Test",
        app_env="testing",
        upload_dir=tmp_path / "uploads",
        data_dir=tmp_path / "data",
        temp_dir=tmp_path / "data" / "tmp",
        chroma_db_dir=tmp_path / "chroma_db",
        chroma_collection_name="documind_eval_unit_test",
        chat_db_path=tmp_path / "data" / "chat_history.db",
        auth_db_path=tmp_path / "data" / "auth.db",
        backup_dir=tmp_path / "backups",
        eval_reports_dir=tmp_path / "data" / "eval_reports",
        auth_enabled=False,
        hybrid_search_enabled=True,
        reranker_enabled=False,
        ocr_enabled=False,
        rag_similarity_threshold=0.95,
    )
    settings.ensure_directories()

    embedder = EmbeddingService(
        model_name="sentence-transformers/all-MiniLM-L6-v2",
        expected_dimension=384,
        batch_size=8,
        model=_EvalKeywordEmbeddingModel(),
    )
    store = ChromaVectorStore(
        persist_directory=settings.chroma_db_dir,
        collection_name=settings.chroma_collection_name,
    )
    memory = ChatMemoryStore(settings.chat_db_path)

    for spec in DEFAULT_EVAL_DOCUMENTS:
        raw, ext = _build_doc_bytes(spec)
        process_single_file_bytes(raw, str(spec["filename"]), ext, settings)
    index_all_documents(settings, embedding_service=embedder, vector_store=store)

    report = evaluate_rag_system(
        settings=settings,
        cases=loaded,
        dataset_name="unit_5_format_eval",
        top_k=5,
        embedding_service=embedder,
        vector_store=store,
        llm_service=_DeterministicEvalLLM(),  # type: ignore[arg-type]
        memory_store=memory,
        save_report=True,
    )

    assert report.dataset_size == len(loaded)
    assert report.mean_hit_rate_at_k >= 0.85
    assert report.mrr > 0.7
    assert report.no_answer_accuracy == 1.0
    assert report.mean_citation_correctness > 0.7
    assert len(report.limitations) >= 1

    saved_files = list(settings.eval_reports_dir.glob("eval_report_*.json"))
    assert len(saved_files) == 1
