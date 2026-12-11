"""Query normalization, follow-up resolution, and optional multi-query/LLM rewriting."""

from __future__ import annotations

import logging
import re
from dataclasses import dataclass
from typing import Optional, Sequence

from app.config import Settings
from app.rag.llm import GroqLLMService

logger = logging.getLogger(__name__)

_MULTI_WS_RE = re.compile(r"\s+")
_FOLLOWUP_HINT_RE = re.compile(
    r"\b(it|its|this|that|these|those|they|them|their|example|examples|advantage|advantages|"
    r"disadvantage|disadvantages|benefit|benefits|limitation|limitations|elaborate|clarify|"
    r"more|else|previous|above|same|compare|difference|why|how so)\b",
    re.IGNORECASE,
)


@dataclass(frozen=True)
class TransformedQuery:
    """Result of query normalization and optional follow-up/multi-query enhancement."""

    original_query: str
    normalized_query: str
    search_queries: list[str]
    was_rewritten: bool = False


def normalize_query(text: str) -> str:
    """Normalize excessive whitespace without distorting technical identifiers."""
    return _MULTI_WS_RE.sub(" ", (text or "").strip())


def is_ambiguous_followup(question: str) -> bool:
    """Detect short or anaphoric follow-up questions that reference prior conversation turns."""
    words = question.split()
    if len(words) <= 5:
        return True
    return bool(_FOLLOWUP_HINT_RE.search(question))


def _resolve_followup_deterministically(
    normalized_query: str,
    recent_history: Sequence[dict[str, str]],
) -> Optional[str]:
    """Combine prior user topic with follow-up question without extra LLM calls."""
    if not recent_history or not is_ambiguous_followup(normalized_query):
        return None

    for msg in reversed(recent_history):
        if msg.get("role") == "user" and msg.get("content"):
            prev_q = normalize_query(msg["content"])
            if prev_q and prev_q.lower() != normalized_query.lower():
                return f"{prev_q} — {normalized_query}"
    return None


def _rewrite_with_llm(
    normalized_query: str,
    recent_history: Sequence[dict[str, str]],
    llm_service: GroqLLMService,
) -> Optional[str]:
    """Optionally use Groq to rewrite an ambiguous follow-up into a standalone search query."""
    history_lines = [
        f"{m.get('role', 'user').title()}: {normalize_query(m.get('content', ''))}"
        for m in recent_history[-4:]
        if m.get("content")
    ]
    if not history_lines:
        return None

    sys_prompt = (
        "Rewrite the follow-up question into a single standalone search query using ONLY terms "
        "already implied by the conversation history. Do not invent facts or answer the question. "
        "Return only the rewritten search query."
    )
    user_prompt = "Conversation:\n" + "\n".join(history_lines) + f"\n\nFollow-up question: {normalized_query}"
    try:
        rewritten = normalize_query(
            llm_service.generate_answer(
                system_prompt=sys_prompt,
                user_prompt=user_prompt,
                temperature=0.0,
                max_tokens=128,
            )
        )
        return rewritten if rewritten and len(rewritten) <= 300 else None
    except Exception as exc:
        logger.warning("Optional LLM query rewrite failed (%s); using deterministic fallback.", exc)
        return None


def transform_query(
    question: str,
    recent_history: Sequence[dict[str, str]],
    settings: Settings,
    llm_service: Optional[GroqLLMService] = None,
) -> TransformedQuery:
    """
    Transform a user question into one or more clean search queries while preserving the original.
    """
    normalized = normalize_query(question)
    if not settings.query_transform_enabled:
        return TransformedQuery(
            original_query=question.strip(),
            normalized_query=normalized,
            search_queries=[normalized],
            was_rewritten=False,
        )

    resolved: Optional[str] = None
    if recent_history and is_ambiguous_followup(normalized):
        if settings.query_rewrite_use_llm and llm_service is not None and llm_service.is_configured:
            resolved = _rewrite_with_llm(normalized, recent_history, llm_service)
        if not resolved:
            resolved = _resolve_followup_deterministically(normalized, recent_history)

    primary_query = resolved or normalized
    queries = [primary_query]

    if settings.multi_query_enabled and resolved and normalized not in queries:
        queries.append(normalized)

    return TransformedQuery(
        original_query=question.strip(),
        normalized_query=normalized,
        search_queries=queries,
        was_rewritten=bool(resolved and resolved != normalized),
    )
