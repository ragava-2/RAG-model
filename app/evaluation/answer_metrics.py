"""Deterministic answer quality, grounding, citation, and no-answer metrics."""

from __future__ import annotations

import re
from typing import Optional, Sequence

from app.schemas import SourceCitation

_TOKEN_RE = re.compile(r"[a-z0-9]{2,}")
_STOPWORDS = {
    "the", "and", "for", "with", "that", "this", "from", "are", "was", "were",
    "have", "has", "had", "into", "about", "what", "which", "when", "where",
    "how", "why", "can", "will", "your", "their", "they", "them", "its", "not",
    "is", "in", "on", "at", "to", "of", "by", "an", "as", "or", "be",
}


def _content_tokens(text: str) -> set[str]:
    return {t for t in _TOKEN_RE.findall((text or "").lower()) if t not in _STOPWORDS}


def compute_answer_relevance(
    question: str,
    answer: str,
    reference_answer: str = "",
) -> float:
    """
    Estimate lexical/topical overlap between the generated answer and reference answer (or question).

    Note: Automated lexical overlap is an approximate proxy and not equivalent to human judgment.
    """
    ans_tokens = _content_tokens(answer)
    if not ans_tokens:
        return 0.0

    target_text = reference_answer.strip() if reference_answer and reference_answer.strip() else question
    target_tokens = _content_tokens(target_text)
    if not target_tokens:
        return 0.0

    recall = len(ans_tokens & target_tokens) / len(target_tokens)
    return round(min(1.0, recall), 4)


def compute_faithfulness(answer: str, retrieved_texts: Sequence[str]) -> float:
    """
    Measure the fraction of content tokens in the answer that are grounded in retrieved chunks.
    """
    ans_tokens = _content_tokens(answer)
    if not ans_tokens:
        return 0.0
    ctx_tokens = _content_tokens(" ".join(retrieved_texts))
    if not ctx_tokens:
        return 0.0
    grounded = len(ans_tokens & ctx_tokens) / len(ans_tokens)
    return round(min(1.0, grounded), 4)


def compute_context_relevance(question: str, retrieved_texts: Sequence[str]) -> float:
    """
    Measure overlap between question content terms and retrieved chunk texts.
    """
    q_tokens = _content_tokens(question)
    if not q_tokens or not retrieved_texts:
        return 0.0
    ctx_tokens = _content_tokens(" ".join(retrieved_texts))
    return round(len(q_tokens & ctx_tokens) / len(q_tokens), 4)


def compute_citation_correctness(
    cited_sources: Sequence[SourceCitation],
    expected_doc_names: Sequence[str],
    retrieved_chunk_ids: Sequence[str],
    expected_page_number: Optional[int] = None,
) -> float:
    """
    Verify that cited chunks exist in retrieved results and cover expected document/page targets.
    """
    if not cited_sources:
        return 0.0 if expected_doc_names else 1.0

    retrieved_set = set(retrieved_chunk_ids)
    valid_refs = sum(1 for s in cited_sources if s.chunk_id in retrieved_set)
    ref_ratio = valid_refs / len(cited_sources)

    if not expected_doc_names:
        return round(ref_ratio, 4)

    cited_doc_names = {s.document_name for s in cited_sources}
    expected_set = set(expected_doc_names)
    doc_coverage = len(cited_doc_names & expected_set) / len(expected_set)

    page_factor = 1.0
    if expected_page_number is not None:
        page_factor = 1.0 if any(s.page_number == expected_page_number for s in cited_sources) else 0.5

    return round(0.5 * ref_ratio + 0.5 * doc_coverage * page_factor, 4)


def evaluate_no_answer(answerable: bool, generated_status: str) -> bool:
    """Return True when answerability expectation matches the RAG pipeline status."""
    if answerable:
        return generated_status == "success"
    return generated_status == "no_answer"
