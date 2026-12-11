"""Document indexing pipeline bridging Phase 1 chunks with ChromaDB."""

from __future__ import annotations

import logging
from datetime import datetime, timezone
from typing import Optional

from app.config import Settings
from app.ingestion.pipeline import (
    DocumentNotFoundError,
    list_document_records,
    load_document_record,
    save_document_record,
    validate_document_id,
)
from app.rag.embeddings import EmbeddingService, get_embedding_service
from app.rag.vector_store import ChromaVectorStore, get_vector_store
from app.schemas import (
    DeleteIndexResponse,
    IndexAllResponse,
    IndexDocumentResponse,
    IndexingStatusResponse,
    StoredDocumentRecord,
    TextChunk,
)

logger = logging.getLogger(__name__)


def _filter_valid_chunks(record: StoredDocumentRecord) -> tuple[list[TextChunk], int]:
    """Filter out empty chunks and verify required source metadata."""
    valid_chunks: list[TextChunk] = []
    skipped_empty = 0
    seen_ids: set[str] = set()

    for chunk in record.chunks:
        if not chunk.chunk_text or not chunk.chunk_text.strip():
            skipped_empty += 1
            continue

        chunk_id = chunk.chunk_id.strip() if chunk.chunk_id else f"{record.document_id}_chunk_{chunk.chunk_index}"
        if chunk_id in seen_ids:
            logger.warning(
                "Duplicate chunk_id '%s' encountered in document_id=%s; skipping duplicate.",
                chunk_id,
                record.document_id,
            )
            continue
        seen_ids.add(chunk_id)

        valid_chunks.append(
            TextChunk(
                chunk_id=chunk_id,
                document_id=record.document_id,
                document_name=chunk.document_name or record.document_name,
                file_type=(chunk.file_type or record.file_type).lower(),
                chunk_index=chunk.chunk_index,
                chunk_text=chunk.chunk_text.strip(),
                page_number=chunk.page_number,
                sheet_name=chunk.sheet_name,
            )
        )

    return valid_chunks, skipped_empty


def index_document(
    document_id: str,
    settings: Settings,
    embedding_service: Optional[EmbeddingService] = None,
    vector_store: Optional[ChromaVectorStore] = None,
    owner_id: Optional[str] = None,
) -> IndexDocumentResponse:
    """
    Generate batch embeddings for a Phase 1 document and store them in ChromaDB.

    Re-indexing replaces only the target document's existing vectors.
    """
    validate_document_id(document_id)
    record = load_document_record(document_id, settings, owner_id=owner_id)

    if record.status != "processed":
        msg = (
            f"Document '{record.document_name}' has status '{record.status}' and cannot be indexed."
        )
        logger.info("Skipping indexing for document_id=%s: %s", document_id, msg)
        return IndexDocumentResponse(
            document_id=record.document_id,
            document_name=record.document_name,
            status="skipped",
            indexed_chunk_count=0,
            skipped_empty_chunks=0,
            error_message=msg,
        )

    valid_chunks, skipped_empty = _filter_valid_chunks(record)
    if not valid_chunks:
        error_msg = "Document has no non-empty chunks available for indexing."
        record.indexing_status = "failed"
        record.indexed_chunk_count = 0
        record.indexed_at = None
        record.indexing_error = error_msg
        save_document_record(record, settings)
        return IndexDocumentResponse(
            document_id=record.document_id,
            document_name=record.document_name,
            status="failed",
            indexed_chunk_count=0,
            skipped_empty_chunks=skipped_empty,
            error_message=error_msg,
        )

    embedder = embedding_service or get_embedding_service(settings)
    store = vector_store or get_vector_store(settings)

    try:
        texts = [chunk.chunk_text for chunk in valid_chunks]
        embeddings = embedder.embed_texts(texts, batch_size=settings.embedding_batch_size)
    except Exception as exc:
        error_msg = f"Embedding generation failed: {exc}"
        logger.error("Indexing failed for document_id=%s: %s", document_id, error_msg)
        record.indexing_status = "failed"
        record.indexed_chunk_count = 0
        record.indexing_error = error_msg
        save_document_record(record, settings)
        return IndexDocumentResponse(
            document_id=record.document_id,
            document_name=record.document_name,
            status="failed",
            indexed_chunk_count=0,
            skipped_empty_chunks=skipped_empty,
            error_message=error_msg,
        )

    now = datetime.now(timezone.utc)
    now_iso = now.isoformat()

    try:
        # Replace only this document's previous vectors so stale chunks never remain
        store.delete_document(record.document_id)
        stored_count = store.upsert_chunks(
            valid_chunks,
            embeddings,
            ingestion_timestamp=now_iso,
            owner_id=record.owner_id,
        )
    except Exception as exc:
        error_msg = f"Vector database storage failed: {exc}"
        logger.error("Vector store failure for document_id=%s: %s", document_id, error_msg)
        record.indexing_status = "failed"
        record.indexed_chunk_count = 0
        record.indexing_error = error_msg
        save_document_record(record, settings)
        return IndexDocumentResponse(
            document_id=record.document_id,
            document_name=record.document_name,
            status="failed",
            indexed_chunk_count=0,
            skipped_empty_chunks=skipped_empty,
            error_message=error_msg,
        )

    record.indexing_status = "indexed"
    record.indexed_chunk_count = stored_count
    record.indexed_at = now
    record.indexing_error = None
    save_document_record(record, settings)

    logger.info(
        "Indexed document_id=%s (%s): chunks=%d, skipped_empty=%d",
        record.document_id,
        record.document_name,
        stored_count,
        skipped_empty,
    )

    return IndexDocumentResponse(
        document_id=record.document_id,
        document_name=record.document_name,
        status="indexed",
        indexed_chunk_count=stored_count,
        skipped_empty_chunks=skipped_empty,
        indexed_at=now,
    )


def index_all_documents(
    settings: Settings,
    embedding_service: Optional[EmbeddingService] = None,
    vector_store: Optional[ChromaVectorStore] = None,
    owner_id: Optional[str] = None,
) -> IndexAllResponse:
    """Index all processed documents currently registered in Phase 1 storage."""
    records = list_document_records(settings, owner_id=owner_id)
    if not records:
        return IndexAllResponse(
            message="No uploaded documents found to index.",
            total_documents=0,
            indexed_documents=0,
            skipped_documents=0,
            failed_documents=0,
            total_indexed_chunks=0,
            results=[],
        )

    embedder = embedding_service or get_embedding_service(settings)
    store = vector_store or get_vector_store(settings)
    results: list[IndexDocumentResponse] = []

    for record in records:
        try:
            res = index_document(
                record.document_id,
                settings,
                embedding_service=embedder,
                vector_store=store,
                owner_id=owner_id,
            )
            results.append(res)
        except Exception as exc:
            logger.exception("Unexpected failure indexing document_id=%s: %s", record.document_id, exc)
            results.append(
                IndexDocumentResponse(
                    document_id=record.document_id,
                    document_name=record.document_name,
                    status="failed",
                    indexed_chunk_count=0,
                    error_message=str(exc),
                )
            )

    indexed_docs = sum(1 for r in results if r.status == "indexed")
    skipped_docs = sum(1 for r in results if r.status == "skipped")
    failed_docs = sum(1 for r in results if r.status == "failed")
    total_chunks = sum(r.indexed_chunk_count for r in results)

    if failed_docs > 0 and indexed_docs > 0:
        message = f"Indexed {indexed_docs} document(s) with {failed_docs} failure(s)."
    elif failed_docs > 0 and indexed_docs == 0:
        message = "Indexing failed for all eligible documents."
    elif indexed_docs == 0 and skipped_docs > 0:
        message = "No eligible processed documents were available for indexing."
    else:
        message = f"Successfully indexed {indexed_docs} document(s) ({total_chunks} chunk(s))."

    return IndexAllResponse(
        message=message,
        total_documents=len(records),
        indexed_documents=indexed_docs,
        skipped_documents=skipped_docs,
        failed_documents=failed_docs,
        total_indexed_chunks=total_chunks,
        results=results,
    )


def delete_document_index(
    document_id: str,
    settings: Settings,
    vector_store: Optional[ChromaVectorStore] = None,
    owner_id: Optional[str] = None,
) -> DeleteIndexResponse:
    """Remove a document's vectors from ChromaDB and reset its indexing metadata."""
    validate_document_id(document_id)
    store = vector_store or get_vector_store(settings)

    record: Optional[StoredDocumentRecord] = None
    try:
        record = load_document_record(document_id, settings, owner_id=owner_id)
    except DocumentNotFoundError:
        record = None

    deleted_chunks = store.delete_document(document_id, owner_id=owner_id)
    if record is None and deleted_chunks == 0:
        raise DocumentNotFoundError(f"Document '{document_id}' was not found.")

    if record is not None:
        record.indexing_status = "not_indexed"
        record.indexed_chunk_count = 0
        record.indexed_at = None
        record.indexing_error = None
        save_document_record(record, settings)

    return DeleteIndexResponse(
        message=f"Removed {deleted_chunks} vector(s) for document '{document_id}'.",
        document_id=document_id,
        deleted_chunks=deleted_chunks,
    )


def get_indexing_status(
    settings: Settings,
    vector_store: Optional[ChromaVectorStore] = None,
    owner_id: Optional[str] = None,
) -> IndexingStatusResponse:
    """Aggregate indexing status across persisted document metadata and ChromaDB."""
    records = list_document_records(settings, owner_id=owner_id)
    store = vector_store or get_vector_store(settings)
    stats = store.get_stats(owner_id=owner_id)

    indexed_docs = sum(1 for r in records if r.indexing_status == "indexed")
    failed_docs = sum(1 for r in records if r.indexing_status == "failed")
    not_indexed_docs = len(records) - indexed_docs - failed_docs
    total_chunks_available = sum(r.chunk_count for r in records)

    return IndexingStatusResponse(
        total_documents=len(records),
        indexed_documents=indexed_docs,
        not_indexed_documents=not_indexed_docs,
        failed_documents=failed_docs,
        total_chunks_available=total_chunks_available,
        total_indexed_chunks=stats["total_stored_chunks"],
        embedding_model=settings.embedding_model_name,
        embedding_dimension=settings.embedding_dimension,
        vector_store_status=stats["status"],
        collection_name=stats["collection_name"],
    )
