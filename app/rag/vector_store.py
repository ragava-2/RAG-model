"""Persistent ChromaDB vector store wrapper for DocuMind AI."""

from __future__ import annotations

import logging
import threading
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Optional, Sequence

import chromadb
import numpy as np

from app.config import Settings
from app.schemas import TextChunk

logger = logging.getLogger(__name__)

_DEFAULT_UPSERT_BATCH_SIZE = 250


class VectorStoreError(Exception):
    """Raised when a ChromaDB persistence or query operation fails."""


def _build_chroma_metadata(
    chunk: TextChunk,
    ingestion_timestamp: str,
    owner_id: str = "default",
) -> dict[str, str | int | float | bool]:
    """Convert a TextChunk into ChromaDB-compatible scalar metadata."""
    meta: dict[str, str | int | float | bool] = {
        "chunk_id": str(chunk.chunk_id),
        "document_id": str(chunk.document_id),
        "document_name": str(chunk.document_name),
        "file_type": str(chunk.file_type).lower(),
        "chunk_index": int(chunk.chunk_index),
        "ingestion_timestamp": str(ingestion_timestamp),
        "owner_id": str(owner_id or "default"),
    }
    if chunk.page_number is not None:
        meta["page_number"] = int(chunk.page_number)
    if chunk.sheet_name is not None and str(chunk.sheet_name).strip():
        meta["sheet_name"] = str(chunk.sheet_name)
    return meta


def _build_where_filter(
    document_id: Optional[str] = None,
    file_type: Optional[str] = None,
    owner_id: Optional[str] = None,
) -> Optional[dict[str, Any]]:
    """Construct a ChromaDB metadata filter dictionary."""
    clauses: list[dict[str, Any]] = []
    if owner_id:
        clauses.append({"owner_id": owner_id})
    if document_id:
        clauses.append({"document_id": document_id})
    if file_type:
        clauses.append({"file_type": file_type.lstrip(".").lower()})

    if not clauses:
        return None
    if len(clauses) == 1:
        return clauses[0]
    return {"$and": clauses}


class ChromaVectorStore:
    """Persistent ChromaDB store configured for cosine similarity search."""

    def __init__(
        self,
        persist_directory: Path,
        collection_name: str = "documind_knowledge",
        embedding_model: str = "sentence-transformers/all-MiniLM-L6-v2",
        embedding_dimension: int = 384,
    ) -> None:
        self.persist_directory = Path(persist_directory).resolve()
        self.collection_name = collection_name.strip()
        self.embedding_model = embedding_model
        self.embedding_dimension = embedding_dimension
        self._lock = threading.Lock()

        self.persist_directory.mkdir(parents=True, exist_ok=True)
        try:
            self._client = chromadb.PersistentClient(path=str(self.persist_directory))
            self._collection = self._get_or_create_collection()
            logger.info(
                "Initialized ChromaDB PersistentClient at '%s' (collection='%s', count=%d)",
                self.persist_directory,
                self.collection_name,
                self._collection.count(),
            )
        except Exception as exc:
            logger.exception("Failed to initialize ChromaDB at '%s': %s", self.persist_directory, exc)
            raise VectorStoreError(f"Failed to initialize ChromaDB vector store: {exc}") from exc

    def _get_or_create_collection(self):
        """Get existing collection or create a new cosine-configured collection."""
        return self._client.get_or_create_collection(
            name=self.collection_name,
            metadata={
                "hnsw:space": "cosine",
                "embedding_model": self.embedding_model,
                "embedding_dimension": str(self.embedding_dimension),
                "description": "DocuMind AI multi-document knowledge base",
            },
        )

    @property
    def collection(self):
        """Return the active ChromaDB collection, recreating gracefully if missing."""
        try:
            # Verify collection still exists on the client
            self._collection.count()
            return self._collection
        except Exception:
            logger.warning(
                "ChromaDB collection '%s' was unavailable; re-initializing.",
                self.collection_name,
            )
            self._collection = self._get_or_create_collection()
            return self._collection

    def upsert_chunks(
        self,
        chunks: Sequence[TextChunk],
        embeddings: np.ndarray,
        ingestion_timestamp: Optional[str] = None,
        batch_size: int = _DEFAULT_UPSERT_BATCH_SIZE,
        owner_id: str = "default",
    ) -> int:
        """
        Insert or update chunk vectors, text, and metadata in ChromaDB in batches.

        Uses upsert so duplicate chunk IDs are replaced safely without error.
        """
        if len(chunks) != len(embeddings):
            raise ValueError(
                f"Chunk count ({len(chunks)}) does not match embedding count ({len(embeddings)})."
            )
        if not chunks:
            return 0

        timestamp = ingestion_timestamp or datetime.now(timezone.utc).isoformat()
        ids = [chunk.chunk_id for chunk in chunks]
        documents = [chunk.chunk_text for chunk in chunks]
        metadatas = [_build_chroma_metadata(chunk, timestamp, owner_id=owner_id) for chunk in chunks]
        vectors = np.asarray(embeddings, dtype=np.float32).tolist()

        try:
            with self._lock:
                col = self.collection
                for start in range(0, len(ids), batch_size):
                    end = start + batch_size
                    col.upsert(
                        ids=ids[start:end],
                        embeddings=vectors[start:end],
                        documents=documents[start:end],
                        metadatas=metadatas[start:end],
                    )
            return len(ids)
        except Exception as exc:
            logger.exception("Failed to upsert %d chunks into ChromaDB: %s", len(ids), exc)
            raise VectorStoreError(f"Failed to store vectors in ChromaDB: {exc}") from exc

    def delete_document(self, document_id: str, owner_id: Optional[str] = None) -> int:
        """
        Delete all vectors belonging to a single document (scoped by owner_id when provided)
        without affecting others.

        Returns the number of deleted chunks.
        """
        if not document_id or not document_id.strip():
            raise ValueError("document_id must not be empty.")

        where_filter = _build_where_filter(document_id=document_id, owner_id=owner_id)
        try:
            with self._lock:
                col = self.collection
                existing = col.get(where=where_filter, include=[])
                existing_ids = existing.get("ids") or []
                if not existing_ids:
                    return 0
                col.delete(where=where_filter)
                logger.info(
                    "Deleted %d vector(s) for document_id=%s from '%s'",
                    len(existing_ids),
                    document_id,
                    self.collection_name,
                )
                return len(existing_ids)
        except Exception as exc:
            logger.exception("Failed to delete vectors for document_id=%s: %s", document_id, exc)
            raise VectorStoreError(f"Failed to delete document vectors from ChromaDB: {exc}") from exc

    def get_document_chunks(
        self,
        document_id: str,
        owner_id: Optional[str] = None,
    ) -> list[dict[str, Any]]:
        """Retrieve all stored chunks and metadata for a specific document sorted by chunk_index."""
        if not document_id or not document_id.strip():
            raise ValueError("document_id must not be empty.")

        where_filter = _build_where_filter(document_id=document_id, owner_id=owner_id)
        try:
            col = self.collection
            raw = col.get(
                where=where_filter,
                include=["documents", "metadatas"],
            )
        except Exception as exc:
            logger.exception("Failed to retrieve chunks for document_id=%s: %s", document_id, exc)
            raise VectorStoreError(f"Failed to retrieve document chunks from ChromaDB: {exc}") from exc

        ids = raw.get("ids") or []
        docs = raw.get("documents") or []
        metas = raw.get("metadatas") or []

        records: list[dict[str, Any]] = []
        for chunk_id, text, meta in zip(ids, docs, metas):
            meta_dict = meta or {}
            records.append(
                {
                    "chunk_id": meta_dict.get("chunk_id", chunk_id),
                    "document_id": meta_dict.get("document_id", document_id),
                    "document_name": meta_dict.get("document_name", ""),
                    "file_type": meta_dict.get("file_type", ""),
                    "chunk_index": int(meta_dict.get("chunk_index", 0)),
                    "chunk_text": text or "",
                    "page_number": meta_dict.get("page_number"),
                    "sheet_name": meta_dict.get("sheet_name"),
                    "ingestion_timestamp": meta_dict.get("ingestion_timestamp"),
                }
            )

        records.sort(key=lambda item: item["chunk_index"])
        return records

    def query(
        self,
        query_embedding: np.ndarray,
        top_k: int = 5,
        document_id: Optional[str] = None,
        file_type: Optional[str] = None,
        owner_id: Optional[str] = None,
    ) -> list[dict[str, Any]]:
        """
        Search ChromaDB using cosine distance and return ranked matches with metadata.

        Cosine distance ranges from 0.0 (identical direction) to 2.0 (opposite);
        lower values indicate closer semantic similarity.
        """
        if top_k <= 0:
            raise ValueError(f"top_k must be positive, got {top_k}.")

        query_vec = np.asarray(query_embedding, dtype=np.float32).reshape(-1)
        if query_vec.shape[0] != self.embedding_dimension:
            raise ValueError(
                f"Query embedding dimension mismatch: expected {self.embedding_dimension}, "
                f"got {query_vec.shape[0]}."
            )

        try:
            col = self.collection
            total_count = col.count()
            if total_count == 0:
                return []

            where_filter = _build_where_filter(
                document_id=document_id,
                file_type=file_type,
                owner_id=owner_id,
            )
            if where_filter is not None:
                matched = col.get(where=where_filter, include=[])
                available_count = len(matched.get("ids") or [])
            else:
                available_count = total_count

            if available_count == 0:
                return []

            n_results = min(top_k, available_count)
            raw = col.query(
                query_embeddings=[query_vec.tolist()],
                n_results=n_results,
                where=where_filter,
                include=["documents", "metadatas", "distances"],
            )
        except Exception as exc:
            logger.exception("ChromaDB query failed: %s", exc)
            raise VectorStoreError(f"Vector search failed: {exc}") from exc

        ids_list = (raw.get("ids") or [[]])[0]
        docs_list = (raw.get("documents") or [[]])[0]
        metas_list = (raw.get("metadatas") or [[]])[0]
        dists_list = (raw.get("distances") or [[]])[0]

        results: list[dict[str, Any]] = []
        for chunk_id, text, meta, dist in zip(ids_list, docs_list, metas_list, dists_list):
            meta_dict = meta or {}
            # Clamp tiny negative floating-point artifacts (e.g., -1e-7) cleanly to 0.0
            cosine_distance = max(0.0, float(dist))
            results.append(
                {
                    "chunk_id": meta_dict.get("chunk_id", chunk_id),
                    "document_id": meta_dict.get("document_id", ""),
                    "document_name": meta_dict.get("document_name", ""),
                    "file_type": meta_dict.get("file_type", ""),
                    "chunk_index": int(meta_dict.get("chunk_index", 0)),
                    "chunk_text": text or "",
                    "page_number": meta_dict.get("page_number"),
                    "sheet_name": meta_dict.get("sheet_name"),
                    "ingestion_timestamp": meta_dict.get("ingestion_timestamp"),
                    "cosine_distance": cosine_distance,
                }
            )

        results.sort(key=lambda item: item["cosine_distance"])
        return results

    def get_stats(self, owner_id: Optional[str] = None) -> dict[str, Any]:
        """Return collection statistics including stored chunk and unique document counts."""
        try:
            col = self.collection
            where_filter = _build_where_filter(owner_id=owner_id)
            total_chunks = col.count()
            unique_doc_ids: set[str] = set()
            matched_chunks = 0
            if total_chunks > 0:
                raw = col.get(where=where_filter, include=["metadatas"]) if where_filter else col.get(include=["metadatas"])
                metas = raw.get("metadatas") or []
                matched_chunks = len(metas)
                for meta in metas:
                    if meta and meta.get("document_id"):
                        unique_doc_ids.add(str(meta["document_id"]))

            return {
                "status": "ready",
                "collection_name": self.collection_name,
                "distance_metric": "cosine",
                "total_stored_chunks": matched_chunks if where_filter else total_chunks,
                "total_indexed_documents": len(unique_doc_ids),
                "document_ids": sorted(unique_doc_ids),
            }
        except Exception as exc:
            logger.exception("Failed to read ChromaDB collection stats: %s", exc)
            raise VectorStoreError(f"Failed to retrieve ChromaDB statistics: {exc}") from exc


_STORE_LOCK = threading.Lock()
_STORE_CACHE: dict[tuple[Path, str], ChromaVectorStore] = {}


def get_vector_store(settings: Settings) -> ChromaVectorStore:
    """Return a cached ChromaVectorStore instance for the configured directory and collection."""
    persist_dir = settings.chroma_db_dir.resolve()
    key = (persist_dir, settings.chroma_collection_name)
    store = _STORE_CACHE.get(key)
    if store is not None:
        return store

    with _STORE_LOCK:
        store = _STORE_CACHE.get(key)
        if store is None:
            store = ChromaVectorStore(
                persist_directory=persist_dir,
                collection_name=settings.chroma_collection_name,
                embedding_model=settings.embedding_model_name,
                embedding_dimension=settings.embedding_dimension,
            )
            _STORE_CACHE[key] = store
        return store
