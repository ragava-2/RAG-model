"""Hybrid retrieval combining ChromaDB dense search and BM25 via Reciprocal Rank Fusion."""

from __future__ import annotations

import logging
from typing import Any, Optional, Sequence

from app.config import Settings
from app.rag.bm25_store import BM25KeywordSearcher
from app.rag.embeddings import EmbeddingService, get_embedding_service
from app.rag.vector_store import ChromaVectorStore, get_vector_store
from app.schemas import SearchResultItem

logger = logging.getLogger(__name__)


def reciprocal_rank_fusion(
    dense_results: Sequence[dict[str, Any]],
    bm25_results: Sequence[dict[str, Any]],
    dense_weight: float = 0.6,
    bm25_weight: float = 0.4,
    rrf_k: int = 60,
    final_top_k: int = 5,
) -> list[SearchResultItem]:
    """
    Fuse dense and BM25 ranked lists with weighted Reciprocal Rank Fusion (RRF).

    Deduplicates by chunk_id while preserving both cosine_distance and bm25_score.
    """
    fused: dict[str, dict[str, Any]] = {}

    for rank, item in enumerate(dense_results, start=1):
        cid = item["chunk_id"]
        entry = fused.setdefault(cid, dict(item))
        entry["cosine_distance"] = float(item.get("cosine_distance", 1.0))
        entry["rrf_score"] = entry.get("rrf_score", 0.0) + (dense_weight / (rrf_k + rank))

    for rank, item in enumerate(bm25_results, start=1):
        cid = item["chunk_id"]
        entry = fused.setdefault(
            cid,
            {
                **item,
                "cosine_distance": float(item.get("cosine_distance", 1.0)),
            },
        )
        entry["bm25_score"] = float(item.get("bm25_score", 0.0))
        entry["rrf_score"] = entry.get("rrf_score", 0.0) + (bm25_weight / (rrf_k + rank))

    ranked = sorted(
        fused.values(),
        key=lambda row: (-float(row.get("rrf_score", 0.0)), float(row.get("cosine_distance", 1.0))),
    )

    output: list[SearchResultItem] = []
    for row in ranked[:final_top_k]:
        output.append(
            SearchResultItem(
                chunk_id=row["chunk_id"],
                document_id=row["document_id"],
                document_name=row["document_name"],
                file_type=row["file_type"],
                chunk_index=int(row["chunk_index"]),
                chunk_text=row["chunk_text"],
                page_number=row.get("page_number"),
                sheet_name=row.get("sheet_name"),
                ingestion_timestamp=row.get("ingestion_timestamp"),
                cosine_distance=float(row.get("cosine_distance", 1.0)),
                bm25_score=row.get("bm25_score"),
                rrf_score=round(float(row.get("rrf_score", 0.0)), 6),
            )
        )
    return output


def hybrid_retrieve(
    query: str,
    settings: Settings,
    dense_top_k: Optional[int] = None,
    bm25_top_k: Optional[int] = None,
    final_top_k: Optional[int] = None,
    document_ids: Optional[Sequence[str]] = None,
    file_type: Optional[str] = None,
    owner_id: Optional[str] = None,
    max_cosine_distance: Optional[float] = None,
    embedding_service: Optional[EmbeddingService] = None,
    vector_store: Optional[ChromaVectorStore] = None,
    bm25_searcher: Optional[BM25KeywordSearcher] = None,
) -> list[SearchResultItem]:
    """
    Execute hybrid dense + BM25 retrieval with optional document/owner filtering.
    """
    d_k = dense_top_k if dense_top_k is not None else settings.dense_top_k
    b_k = bm25_top_k if bm25_top_k is not None else settings.bm25_top_k
    f_k = final_top_k if final_top_k is not None else settings.final_top_k

    store = vector_store or get_vector_store(settings)
    embedder = embedding_service or get_embedding_service(settings)
    bm25 = bm25_searcher or BM25KeywordSearcher()

    query_vector = embedder.embed_query(query)

    # Dense retrieval across all or selected document IDs
    dense_candidates: list[dict[str, Any]] = []
    doc_id_list = [d for d in (document_ids or []) if d]
    if not doc_id_list:
        dense_candidates = store.query(
            query_embedding=query_vector,
            top_k=d_k,
            file_type=file_type,
            owner_id=owner_id,
        )
    else:
        seen_dense: dict[str, dict[str, Any]] = {}
        for doc_id in doc_id_list:
            hits = store.query(
                query_embedding=query_vector,
                top_k=d_k,
                document_id=doc_id,
                file_type=file_type,
                owner_id=owner_id,
            )
            for h in hits:
                existing = seen_dense.get(h["chunk_id"])
                if existing is None or h["cosine_distance"] < existing["cosine_distance"]:
                    seen_dense[h["chunk_id"]] = h
        dense_candidates = sorted(seen_dense.values(), key=lambda x: x["cosine_distance"])[:d_k]

    if max_cosine_distance is not None:
        raw_dist_map = {item["chunk_id"]: float(item["cosine_distance"]) for item in dense_candidates}
        dense_candidates = [
            item for item in dense_candidates if item["cosine_distance"] <= max_cosine_distance
        ]
    else:
        raw_dist_map = {}

    bm25_candidates: list[dict[str, Any]] = []
    if settings.hybrid_search_enabled:
        bm25_candidates = bm25.search(
            query=query,
            settings=settings,
            top_k=b_k,
            document_ids=doc_id_list or None,
            file_type=file_type,
            owner_id=owner_id,
        )
        for b_item in bm25_candidates:
            cid = b_item["chunk_id"]
            if cid in raw_dist_map:
                b_item["cosine_distance"] = raw_dist_map[cid]

    if not dense_candidates and not bm25_candidates:
        return []

    if not settings.hybrid_search_enabled or not bm25_candidates:
        return [
            SearchResultItem(
                chunk_id=row["chunk_id"],
                document_id=row["document_id"],
                document_name=row["document_name"],
                file_type=row["file_type"],
                chunk_index=int(row["chunk_index"]),
                chunk_text=row["chunk_text"],
                page_number=row.get("page_number"),
                sheet_name=row.get("sheet_name"),
                ingestion_timestamp=row.get("ingestion_timestamp"),
                cosine_distance=float(row.get("cosine_distance", 1.0)),
            )
            for row in dense_candidates[:f_k]
        ]

    return reciprocal_rank_fusion(
        dense_results=dense_candidates,
        bm25_results=bm25_candidates,
        dense_weight=settings.hybrid_dense_weight,
        bm25_weight=settings.hybrid_bm25_weight,
        rrf_k=settings.rrf_k,
        final_top_k=f_k,
    )
