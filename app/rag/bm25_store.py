"""BM25 keyword retrieval module over indexed document chunks."""

from __future__ import annotations

import logging
import math
import re
from typing import Any, Optional, Sequence

from rank_bm25 import BM25Okapi

from app.config import Settings
from app.ingestion.pipeline import list_document_records
from app.schemas import StoredDocumentRecord

logger = logging.getLogger(__name__)

_TOKEN_RE = re.compile(r"[a-z0-9_]+")
_BM25_STOPWORDS = frozenset(
    {
        "a", "an", "the", "and", "or", "but", "if", "then", "else", "when", "where",
        "why", "how", "what", "which", "who", "whom", "whose", "is", "are", "was",
        "were", "be", "been", "being", "am", "do", "does", "did", "doing", "have",
        "has", "had", "having", "will", "would", "shall", "should", "can", "could",
        "may", "might", "must", "of", "at", "by", "for", "with", "about", "against",
        "between", "into", "through", "during", "before", "after", "above", "below",
        "to", "from", "up", "down", "in", "out", "on", "off", "over", "under", "as",
        "this", "that", "these", "those", "it", "its", "they", "them", "their", "you",
        "your", "we", "our", "me", "my", "no", "nor", "not", "so", "than", "too",
        "very", "just",
    }
)


def tokenize_text(text: str) -> list[str]:
    """Lowercase alphanumeric tokenization excluding common English stopwords for BM25."""
    if not text:
        return []
    return [tok for tok in _TOKEN_RE.findall(text.lower()) if tok not in _BM25_STOPWORDS]


class BM25KeywordSearcher:
    """Runs BM25Okapi keyword search over indexed document chunks with ownership filtering."""

    def search(
        self,
        query: str,
        settings: Settings,
        top_k: int = 10,
        document_ids: Optional[Sequence[str]] = None,
        file_type: Optional[str] = None,
        owner_id: Optional[str] = None,
        records: Optional[Sequence[StoredDocumentRecord]] = None,
    ) -> list[dict[str, Any]]:
        """
        Score indexed chunks using BM25 and return up to top_k positive matches.
        """
        query_tokens = tokenize_text(query)
        if not query_tokens or top_k <= 0:
            return []

        doc_filter_set = {d for d in (document_ids or []) if d}
        normalized_type = file_type.lstrip(".").lower() if file_type else None

        source_records = (
            list(records)
            if records is not None
            else list_document_records(settings, owner_id=owner_id)
        )

        candidate_chunks: list[dict[str, Any]] = []
        tokenized_corpus: list[list[str]] = []

        for rec in source_records:
            if owner_id is not None and rec.owner_id != owner_id:
                continue
            if rec.indexing_status != "indexed":
                continue
            if doc_filter_set and rec.document_id not in doc_filter_set:
                continue
            if normalized_type and rec.file_type.lower() != normalized_type:
                continue

            ts = rec.indexed_at.isoformat() if rec.indexed_at else rec.uploaded_at.isoformat()
            for chunk in rec.chunks:
                text = (chunk.chunk_text or "").strip()
                if not text:
                    continue
                tokens = tokenize_text(text)
                if not tokens:
                    continue
                tokenized_corpus.append(tokens)
                candidate_chunks.append(
                    {
                        "chunk_id": chunk.chunk_id,
                        "document_id": rec.document_id,
                        "document_name": rec.document_name,
                        "file_type": rec.file_type.lower(),
                        "chunk_index": chunk.chunk_index,
                        "chunk_text": text,
                        "page_number": chunk.page_number,
                        "sheet_name": chunk.sheet_name,
                        "ingestion_timestamp": ts,
                    }
                )

        if not candidate_chunks:
            return []

        bm25 = BM25Okapi(tokenized_corpus)
        # Ensure non-negative IDF even on tiny 1-2 chunk knowledge bases (Lucene BM25+ IDF floor)
        n_docs = len(tokenized_corpus)
        for term, current_idf in list(bm25.idf.items()):
            if current_idf <= 0.0:
                df = bm25.doc_freqs[term] if hasattr(bm25, "doc_freqs") and term in bm25.doc_freqs else sum(
                    1 for doc_toks in tokenized_corpus if term in doc_toks
                )
                bm25.idf[term] = math.log(1.0 + (n_docs - df + 0.5) / (df + 0.5))
        scores = bm25.get_scores(query_tokens)

        ranked_indices = sorted(
            range(len(candidate_chunks)),
            key=lambda idx: float(scores[idx]),
            reverse=True,
        )

        results: list[dict[str, Any]] = []
        for idx in ranked_indices[:top_k]:
            score = float(scores[idx])
            if score <= 0.0:
                continue
            item = dict(candidate_chunks[idx])
            item["bm25_score"] = round(score, 6)
            results.append(item)

        return results
