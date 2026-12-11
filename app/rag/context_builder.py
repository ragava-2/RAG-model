"""Reusable RAG context builder preserving source metadata within size budgets."""

from __future__ import annotations

from dataclasses import dataclass
import re
from typing import Sequence

from app.schemas import SearchResultItem, SourceCitation

_SENTENCE_END_RE = re.compile(r"[.!?](?=\s|$)")


@dataclass(frozen=True)
class BuiltContext:
    """Assembled prompt context paired with exact citations for included chunks."""

    context_text: str
    sources: list[SourceCitation]
    used_chunks: int


def _format_source_header(index: int, item: SearchResultItem) -> str:
    """Build a complete, non-truncated source metadata header for a retrieved chunk."""
    parts = [
        f"Source {index}",
        f"Document: {item.document_name}",
        f"Document ID: {item.document_id}",
        f"Chunk ID: {item.chunk_id}",
        f"Chunk Index: {item.chunk_index}",
    ]
    if item.page_number is not None:
        parts.append(f"Page: {item.page_number}")
    if item.sheet_name:
        parts.append(f"Worksheet: {item.sheet_name}")
    parts.append(f"Cosine Distance: {item.cosine_distance:.4f}")
    return "[" + " | ".join(parts) + "]"


def _rank_key(item: SearchResultItem) -> tuple[int, float, float]:
    """Sort key prioritizing reranker_score (desc), then rrf_score (desc), then cosine_distance (asc)."""
    if item.reranker_score is not None:
        return (0, -float(item.reranker_score), float(item.cosine_distance))
    if item.rrf_score is not None:
        return (1, -float(item.rrf_score), float(item.cosine_distance))
    return (2, float(item.cosine_distance), 0.0)


def _truncate_at_sentence_boundary(text: str, max_len: int) -> str:
    """Truncate text cleanly at the last complete sentence boundary within max_len when possible."""
    if len(text) <= max_len:
        return text
    if max_len <= 20:
        return text[: max(1, max_len)]

    candidate = text[: max_len - 3]
    matches = list(_SENTENCE_END_RE.finditer(candidate))
    if matches:
        last_end = matches[-1].end()
        if last_end >= max_len * 0.45:
            return candidate[:last_end].rstrip()
    return candidate.rstrip() + "..."


def build_context(
    chunks: Sequence[SearchResultItem],
    max_context_chars: int = 6000,
) -> BuiltContext:
    """
    Assemble ranked retrieval chunks into a bounded context string with exact citations.

    - Prioritizes reranked scores, then RRF scores, then cosine distance.
    - Deduplicates by chunk_id and identical text.
    - Never truncates source metadata headers and avoids breaking sentences when trimming.
    - Returns only SourceCitation entries for chunks actually included in context_text.
    """
    if max_context_chars <= 0:
        raise ValueError(f"max_context_chars must be positive, got {max_context_chars}.")

    if not chunks:
        return BuiltContext(context_text="", sources=[], used_chunks=0)

    ordered = sorted(chunks, key=_rank_key)
    seen_chunk_ids: set[str] = set()
    seen_texts: set[str] = set()

    blocks: list[str] = []
    sources: list[SourceCitation] = []
    total_chars = 0
    separator = "\n\n---\n\n"

    for item in ordered:
        text = (item.chunk_text or "").strip()
        if not text:
            continue
        if item.chunk_id in seen_chunk_ids:
            continue
        normalized_text = " ".join(text.split())
        if normalized_text in seen_texts:
            continue

        source_num = len(blocks) + 1
        header = _format_source_header(source_num, item)
        block = f"{header}\n{text}"

        added_sep_len = len(separator) if blocks else 0
        projected_len = total_chars + added_sep_len + len(block)

        if projected_len > max_context_chars:
            if not blocks:
                # Guarantee the top-1 chunk fits without ever truncating its metadata header
                overhead = len(header) + 1
                remaining_for_text = max_context_chars - overhead
                trimmed_body = _truncate_at_sentence_boundary(text, remaining_for_text)
                block = f"{header}\n{trimmed_body}"
            else:
                break

        seen_chunk_ids.add(item.chunk_id)
        seen_texts.add(normalized_text)
        blocks.append(block)
        total_chars += added_sep_len + len(block)

        sources.append(
            SourceCitation(
                document_id=item.document_id,
                document_name=item.document_name,
                chunk_id=item.chunk_id,
                chunk_index=item.chunk_index,
                page_number=item.page_number,
                sheet_name=item.sheet_name,
            )
        )

    return BuiltContext(
        context_text=separator.join(blocks),
        sources=sources,
        used_chunks=len(sources),
    )
