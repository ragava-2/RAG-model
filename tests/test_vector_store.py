"""Automated tests for persistent ChromaDB vector storage and metadata retrieval."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from app.rag.vector_store import ChromaVectorStore
from app.schemas import TextChunk


def _unit_vec(seed_idx: int, dim: int = 384) -> np.ndarray:
    vec = np.zeros(dim, dtype=np.float32)
    vec[seed_idx % dim] = 1.0
    return vec


def _make_chunks() -> tuple[list[TextChunk], np.ndarray]:
    chunks = [
        TextChunk(
            chunk_id="doc1_chunk_0",
            document_id="doc1",
            document_name="Machine_Learning.pdf",
            file_type="pdf",
            chunk_index=0,
            chunk_text="Supervised learning uses labeled training data.",
            page_number=2,
        ),
        TextChunk(
            chunk_id="doc2_chunk_0",
            document_id="doc2",
            document_name="Deep_Learning.xlsx",
            file_type="xlsx",
            chunk_index=0,
            chunk_text="Worksheet: Metrics | Neural network accuracy is 0.96.",
            sheet_name="Metrics",
        ),
    ]
    embeddings = np.stack([_unit_vec(0), _unit_vec(10)], axis=0)
    return chunks, embeddings


def test_collection_creation_insertion_metadata_and_persistence(tmp_path: Path) -> None:
    db_dir = tmp_path / "chroma_db"
    store = ChromaVectorStore(persist_directory=db_dir, collection_name="documind_test")
    chunks, embeddings = _make_chunks()

    stored = store.upsert_chunks(chunks, embeddings, ingestion_timestamp="2026-12-11T10:00:00+00:00")
    assert stored == 2

    stats = store.get_stats()
    assert stats["total_stored_chunks"] == 2
    assert stats["total_indexed_documents"] == 2
    assert stats["distance_metric"] == "cosine"

    # Re-open PersistentClient from disk to simulate application restart
    restarted_store = ChromaVectorStore(persist_directory=db_dir, collection_name="documind_test")
    restarted_stats = restarted_store.get_stats()
    assert restarted_stats["total_stored_chunks"] == 2
    assert restarted_stats["total_indexed_documents"] == 2

    doc1_chunks = restarted_store.get_document_chunks("doc1")
    assert len(doc1_chunks) == 1
    assert doc1_chunks[0]["document_name"] == "Machine_Learning.pdf"
    assert doc1_chunks[0]["page_number"] == 2
    assert doc1_chunks[0]["sheet_name"] is None
    assert doc1_chunks[0]["ingestion_timestamp"] == "2026-12-11T10:00:00+00:00"

    doc2_chunks = restarted_store.get_document_chunks("doc2")
    assert len(doc2_chunks) == 1
    assert doc2_chunks[0]["sheet_name"] == "Metrics"
    assert doc2_chunks[0]["page_number"] is None


def test_vector_query_filtering_and_duplicate_id_upsert(tmp_path: Path) -> None:
    store = ChromaVectorStore(persist_directory=tmp_path / "chroma_db", collection_name="documind_test")
    chunks, embeddings = _make_chunks()
    store.upsert_chunks(chunks, embeddings)

    # Upsert duplicate ID with updated text should replace without duplicating
    updated = [
        TextChunk(
            chunk_id="doc1_chunk_0",
            document_id="doc1",
            document_name="Machine_Learning.pdf",
            file_type="pdf",
            chunk_index=0,
            chunk_text="Supervised learning maps inputs to labels.",
            page_number=3,
        )
    ]
    store.upsert_chunks(updated, np.stack([_unit_vec(0)], axis=0))
    assert store.get_stats()["total_stored_chunks"] == 2

    # Unfiltered query near _unit_vec(0) ranks doc1 first
    results = store.query(_unit_vec(0), top_k=5)
    assert len(results) == 2
    assert results[0]["document_id"] == "doc1"
    assert results[0]["cosine_distance"] < results[1]["cosine_distance"]
    assert results[0]["page_number"] == 3

    # Document ID filter restricts results cleanly even when top_k > matched count
    doc2_only = store.query(_unit_vec(0), top_k=5, document_id="doc2")
    assert len(doc2_only) == 1
    assert doc2_only[0]["document_id"] == "doc2"

    # File type filter
    xlsx_only = store.query(_unit_vec(0), top_k=5, file_type="xlsx")
    assert len(xlsx_only) == 1
    assert xlsx_only[0]["file_type"] == "xlsx"


def test_delete_single_document_and_missing_collection_recovery(tmp_path: Path) -> None:
    store = ChromaVectorStore(persist_directory=tmp_path / "chroma_db", collection_name="documind_test")
    chunks, embeddings = _make_chunks()
    store.upsert_chunks(chunks, embeddings)

    deleted = store.delete_document("doc1")
    assert deleted == 1
    assert store.get_stats()["total_stored_chunks"] == 1
    assert store.get_document_chunks("doc1") == []
    assert len(store.get_document_chunks("doc2")) == 1

    # Deleting non-existent document returns 0 safely
    assert store.delete_document("nonexistent_doc") == 0

    # Simulate externally deleted collection and verify graceful recovery
    store._client.delete_collection("documind_test")
    assert store.get_stats()["total_stored_chunks"] == 0
