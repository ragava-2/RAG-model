"""Post-generation RAG answer grounding and citation verification stage."""

from __future__ import annotations

import re
from typing import Sequence

from app.schemas import AnswerVerification, SearchResultItem, SourceCitation

_WORD_RE = re.compile(r"[a-z0-9]{3,}")
_INSUFFICIENT_PHRASES = (
    "couldn't find sufficient information",
    "could not find sufficient information",
    "do not contain enough information",
    "does not contain enough information",
    "not mentioned in your uploaded documents",
)


def verify_answer(
    answer: str,
    sources: Sequence[SourceCitation],
    retrieved_chunks: Sequence[SearchResultItem],
) -> AnswerVerification:
    """
    Verify citation consistency and basic context grounding after generation.

    This check catches mismatched citations or unsupported empty outputs; it is a
    structural verification signal and not an objective factual truth guarantee.
    """
    cleaned_answer = (answer or "").strip()
    if not cleaned_answer:
        return AnswerVerification(
            verified=False,
            citation_match_rate=0.0,
            insufficient_evidence=True,
            note="Generated answer is empty.",
        )

    lowered = cleaned_answer.lower()
    if any(phrase in lowered for phrase in _INSUFFICIENT_PHRASES):
        return AnswerVerification(
            verified=True,
            citation_match_rate=1.0 if not sources else 0.0,
            insufficient_evidence=True,
            note="Model reported insufficient supporting evidence in retrieved documents.",
        )

    if not retrieved_chunks or not sources:
        return AnswerVerification(
            verified=False,
            citation_match_rate=0.0,
            insufficient_evidence=True,
            note="No retrieved chunks or citations back this answer.",
        )

    chunk_by_id = {c.chunk_id: c for c in retrieved_chunks}
    matched_citations = 0
    for src in sources:
        chunk = chunk_by_id.get(src.chunk_id)
        if chunk is None:
            continue
        if (
            chunk.document_id == src.document_id
            and chunk.document_name == src.document_name
            and chunk.page_number == src.page_number
            and chunk.sheet_name == src.sheet_name
        ):
            matched_citations += 1

    match_rate = matched_citations / len(sources) if sources else 0.0

    # Lightweight lexical grounding check against retrieved context
    context_tokens = set(_WORD_RE.findall(" ".join(c.chunk_text.lower() for c in retrieved_chunks)))
    answer_tokens = set(_WORD_RE.findall(lowered))
    overlap = len(answer_tokens & context_tokens)
    has_evidence = overlap > 0

    verified = match_rate == 1.0 and has_evidence
    note = (
        f"All {matched_citations} citation(s) match retrieved context."
        if verified
        else "Some citations or answer terms could not be verified against retrieved context."
    )
    return AnswerVerification(
        verified=verified,
        citation_match_rate=round(match_rate, 3),
        insufficient_evidence=not has_evidence,
        note=note,
    )
