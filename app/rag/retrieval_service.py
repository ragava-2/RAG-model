"""Semantic and hybrid retrieval engine querying ChromaDB, BM25, and optional reranking."""

from __future__ import annotations

import logging
import time
from typing import Optional

from app.config import Settings
from app.ingestion.pipeline import (
    DocumentNotFoundError,
    load_document_record,
    validate_document_id,
)
from app.monitoring import metrics_registry
from app.rag.bm25_store import BM25KeywordSearcher
from app.rag.embeddings import EmbeddingService, get_embedding_service
from app.rag.hybrid_retriever import hybrid_retrieve
from app.rag.reranker import CrossEncoderReranker, get_reranker
from app.rag.vector_store import ChromaVectorStore, get_vector_store
from app.schemas import (
    DocumentIndexedChunksResponse,
    IndexedChunkRecord,
    SearchResponse,
    VectorStoreStatsResponse,
)

logger = logging.getLogger(__name__)


def search_documents(
    query: str,
    settings: Settings,
    top_k: Optional[int] = None,
    document_id: Optional[str] = None,
    file_type: Optional[str] = None,
    max_cosine_distance: Optional[float] = None,
    owner_id: Optional[str] = None,
    embedding_service: Optional[EmbeddingService] = None,
    vector_store: Optional[ChromaVectorStore] = None,
    reranker: Optional[CrossEncoderReranker] = None,
    bm25_searcher: Optional[BM25KeywordSearcher] = None,
) -> SearchResponse:
    """
    Execute hybrid (ChromaDB dense + BM25 + RRF) or dense search with optional reranking.

    Respects owner_id isolation, document_id, and file_type filters.
    """
    cleaned_query = query.strip() if isinstance(query, str) else ""
    if not cleaned_query:
        raise ValueError("Search query must not be empty.")

    effective_top_k = top_k if top_k is not None else settings.default_top_k
    if effective_top_k <= 0:
        raise ValueError(f"top_k must be positive, got {effective_top_k}.")

    normalized_doc_id: Optional[str] = None
    if document_id is not None and document_id.strip():
        normalized_doc_id = validate_document_id(document_id.strip())

    normalized_file_type: Optional[str] = None
    if file_type is not None and file_type.strip():
        normalized_file_type = file_type.strip().lstrip(".").lower()

    effective_threshold = (
        max_cosine_distance
        if max_cosine_distance is not None
        else settings.default_max_cosine_distance
    )
    if effective_threshold is not None and (effective_threshold < 0.0 or effective_threshold > 2.0):
        raise ValueError(
            f"max_cosine_distance must be between 0.0 and 2.0, got {effective_threshold}."
        )

    store = vector_store or get_vector_store(settings)
    stats = store.get_stats(owner_id=owner_id)
    retrieval_mode = "hybrid" if settings.hybrid_search_enabled else "dense"

    if stats["total_stored_chunks"] == 0:
        return SearchResponse(
            query=cleaned_query,
            top_k=effective_top_k,
            total_results=0,
            applied_max_cosine_distance=effective_threshold,
            filtered_document_id=normalized_doc_id,
            filtered_file_type=normalized_file_type,
            retrieval_mode=retrieval_mode,
            reranked=False,
            results=[],
            message="No indexed documents are currently available in the knowledge base.",
        )

    t0 = time.perf_counter()
    candidate_pool_k = max(effective_top_k, settings.dense_top_k) if settings.reranker_enabled else effective_top_k
    result_items = hybrid_retrieve(
        query=cleaned_query,
        settings=settings,
        dense_top_k=max(candidate_pool_k, settings.dense_top_k),
        bm25_top_k=max(candidate_pool_k, settings.bm25_top_k),
        final_top_k=candidate_pool_k,
        document_ids=[normalized_doc_id] if normalized_doc_id else None,
        file_type=normalized_file_type,
        owner_id=owner_id,
        max_cosine_distance=effective_threshold,
        embedding_service=embedding_service,
        vector_store=store,
        bm25_searcher=bm25_searcher,
    )
    retrieval_ms = (time.perf_counter() - t0) * 1000.0

    reranked = False
    rerank_ms = 0.0
    if settings.reranker_enabled and result_items:
        t1 = time.perf_counter()
        active_reranker = reranker or get_reranker(settings)
        result_items, reranked = active_reranker.rerank(
            query=cleaned_query,
            candidates=result_items,
            top_k=effective_top_k,
        )
        rerank_ms = (time.perf_counter() - t1) * 1000.0
    else:
        result_items = result_items[:effective_top_k]

    metrics_registry.inc_search(retrieval_ms=retrieval_ms, rerank_ms=rerank_ms)

    message: Optional[str] = None
    if not result_items:
        message = "No relevant document chunks matched your query."

    logger.info(
        "Search query=%r mode=%s reranked=%s top_k=%d doc=%s -> %d result(s) (ret=%.1fms, rerank=%.1fms)",
        cleaned_query[:80],
        retrieval_mode,
        reranked,
        effective_top_k,
        normalized_doc_id,
        len(result_items),
        retrieval_ms,
        rerank_ms,
    )

    return SearchResponse(
        query=cleaned_query,
        top_k=effective_top_k,
        total_results=len(result_items),
        applied_max_cosine_distance=effective_threshold,
        filtered_document_id=normalized_doc_id,
        filtered_file_type=normalized_file_type,
        retrieval_mode=retrieval_mode,
        reranked=reranked,
        results=result_items,
        message=message,
    )


def get_indexed_document_chunks(
    document_id: str,
    settings: Settings,
    vector_store: Optional[ChromaVectorStore] = None,
    owner_id: Optional[str] = None,
) -> DocumentIndexedChunksResponse:
    """Retrieve all chunks stored in ChromaDB for a specific document ID (enforcing owner_id)."""
    validate_document_id(document_id)
    store = vector_store or get_vector_store(settings)

    record = None
    try:
        record = load_document_record(document_id, settings, owner_id=owner_id)
    except DocumentNotFoundError:
        record = None

    raw_chunks = store.get_document_chunks(document_id, owner_id=owner_id)
    if record is None and not raw_chunks:
        raise DocumentNotFoundError(f"Document '{document_id}' was not found.")

    document_name = (
        record.document_name
        if record is not None
        else (raw_chunks[0]["document_name"] if raw_chunks else "")
    )
    chunk_models = [IndexedChunkRecord.model_validate(c) for c in raw_chunks]

    return DocumentIndexedChunksResponse(
        document_id=document_id,
        document_name=document_name,
        total_indexed_chunks=len(chunk_models),
        chunks=chunk_models,
    )


def get_vector_store_stats(
    settings: Settings,
    vector_store: Optional[ChromaVectorStore] = None,
    owner_id: Optional[str] = None,
) -> VectorStoreStatsResponse:
    """Return ChromaDB collection and embedding configuration statistics."""
    store = vector_store or get_vector_store(settings)
    stats = store.get_stats(owner_id=owner_id)
    from app.rag.embeddings import resolve_embedding_device

    device = resolve_embedding_device(settings.embedding_device, enable_cuda=settings.enable_cuda)
    return VectorStoreStatsResponse(
        status=stats["status"],
        collection_name=stats["collection_name"],
        distance_metric=stats["distance_metric"],
        total_stored_chunks=stats["total_stored_chunks"],
        total_indexed_documents=stats["total_indexed_documents"],
        embedding_model=settings.embedding_model_name,
        embedding_dimension=settings.embedding_dimension,
        device=device,
    )
