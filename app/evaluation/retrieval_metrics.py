"""Information retrieval evaluation metrics (Precision@K, Recall@K, MRR, Hit Rate@K, nDCG@K)."""

from __future__ import annotations

import math
from typing import Sequence


def precision_at_k(retrieved: Sequence[str], relevant: Sequence[str], k: int) -> float:
    """Fraction of top-k retrieved items that belong to the relevant set."""
    if k <= 0 or not relevant:
        return 0.0
    top_k = list(retrieved)[:k]
    if not top_k:
        return 0.0
    rel_set = set(relevant)
    hits = sum(1 for item in top_k if item in rel_set)
    return round(hits / len(top_k), 4)


def recall_at_k(retrieved: Sequence[str], relevant: Sequence[str], k: int) -> float:
    """Fraction of relevant items recovered within the top-k retrieved items."""
    if k <= 0 or not relevant:
        return 0.0
    rel_set = set(relevant)
    top_k = set(list(retrieved)[:k])
    hits = len(top_k & rel_set)
    return round(hits / len(rel_set), 4)


def reciprocal_rank(retrieved: Sequence[str], relevant: Sequence[str]) -> float:
    """1 / rank of the first relevant item in retrieved (1-indexed), or 0.0 if absent."""
    if not relevant:
        return 0.0
    rel_set = set(relevant)
    for rank, item in enumerate(retrieved, start=1):
        if item in rel_set:
            return round(1.0 / rank, 4)
    return 0.0


def hit_rate_at_k(retrieved: Sequence[str], relevant: Sequence[str], k: int) -> float:
    """1.0 if at least one relevant item appears in top-k, else 0.0."""
    if k <= 0 or not relevant:
        return 0.0
    rel_set = set(relevant)
    return 1.0 if any(item in rel_set for item in list(retrieved)[:k]) else 0.0


def ndcg_at_k(retrieved: Sequence[str], relevant: Sequence[str], k: int) -> float:
    """Normalized Discounted Cumulative Gain at rank k for binary relevance."""
    if k <= 0 or not relevant:
        return 0.0
    rel_set = set(relevant)
    top_k = list(retrieved)[:k]

    # Deduplicate retrieved IDs when computing binary DCG so repeated items aren't double-counted
    seen: set[str] = set()
    dcg = 0.0
    for idx, item in enumerate(top_k, start=1):
        if item in rel_set and item not in seen:
            seen.add(item)
            dcg += 1.0 / math.log2(idx + 1)

    ideal_count = min(len(rel_set), k)
    idcg = sum(1.0 / math.log2(idx + 1) for idx in range(1, ideal_count + 1))
    if idcg == 0.0:
        return 0.0
    return round(dcg / idcg, 4)
