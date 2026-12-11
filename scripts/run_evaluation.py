"""Reproducible RAG evaluation runner against the 5-format benchmark dataset."""

from __future__ import annotations

import io
import json
import sys
import tempfile
from pathlib import Path

import docx
import fitz
import openpyxl

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from app.config import Settings
from app.evaluation.dataset import DEFAULT_EVAL_DOCUMENTS
from app.evaluation.evaluator import evaluate_rag_system
from app.ingestion.pipeline import process_single_file_bytes
from app.rag.chat_memory import ChatMemoryStore
from app.rag.embeddings import get_embedding_service
from app.rag.indexing_service import index_all_documents
from app.rag.llm import get_llm_service
from app.rag.reranker import get_reranker
from app.rag.vector_store import ChromaVectorStore


def _build_sample_bytes(doc_spec: dict[str, object]) -> tuple[bytes, str]:
    ftype = str(doc_spec["file_type"])
    if ftype == "pdf":
        d = fitz.open()
        for page_text in doc_spec["pages"]:  # type: ignore[index]
            page = d.new_page()
            page.insert_text((72, 72), str(page_text))
        data = d.tobytes()
        d.close()
        return data, ".pdf"
    if ftype == "docx":
        buf = io.BytesIO()
        d = docx.Document()
        for p in doc_spec["paragraphs"]:  # type: ignore[index]
            d.add_paragraph(str(p))
        d.save(buf)
        return buf.getvalue(), ".docx"
    if ftype == "xlsx":
        buf = io.BytesIO()
        wb = openpyxl.Workbook()
        sheets: dict = doc_spec["sheets"]  # type: ignore[assignment]
        first = True
        for name, rows in sheets.items():
            ws = wb.active if first else wb.create_sheet(name)
            ws.title = name
            first = False
            for r in rows:
                ws.append(list(r))
        wb.save(buf)
        wb.close()
        return buf.getvalue(), ".xlsx"
    return str(doc_spec["text"]).encode("utf-8"), f".{ftype}"


def main() -> None:
    base_settings = Settings()
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
        tdir = Path(tmp)
        eval_settings = Settings(
            upload_dir=tdir / "uploads",
            data_dir=tdir / "data",
            temp_dir=tdir / "data" / "tmp",
            chroma_db_dir=tdir / "chroma_db",
            chroma_collection_name="documind_eval_run",
            chat_db_path=tdir / "data" / "chat.db",
            auth_db_path=tdir / "data" / "auth.db",
            backup_dir=tdir / "backups",
            groq_api_key=base_settings.groq_api_key,
            groq_model=base_settings.groq_model,
            hybrid_search_enabled=base_settings.hybrid_search_enabled,
            reranker_enabled=base_settings.reranker_enabled,
            auth_enabled=False,
        )
        eval_settings.ensure_directories()

        embedder = get_embedding_service(eval_settings)
        store = ChromaVectorStore(
            persist_directory=eval_settings.chroma_db_dir,
            collection_name=eval_settings.chroma_collection_name,
        )
        memory = ChatMemoryStore(db_path=eval_settings.chat_db_path)
        reranker = get_reranker(eval_settings)
        llm = get_llm_service(eval_settings)

        for spec in DEFAULT_EVAL_DOCUMENTS:
            raw, ext = _build_sample_bytes(spec)
            process_single_file_bytes(raw, str(spec["filename"]), ext, eval_settings, owner_id="eval")

        index_all_documents(eval_settings, embedding_service=embedder, vector_store=store, owner_id="eval")
        report = evaluate_rag_system(
            settings=eval_settings,
            owner_id="eval",
            embedding_service=embedder,
            vector_store=store,
            llm_service=llm,
            memory_store=memory,
            reranker=reranker,
            save_report=False,
        )
        print(json.dumps(report.model_dump(mode="json"), indent=2))


if __name__ == "__main__":
    main()
