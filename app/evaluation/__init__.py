"""RAG evaluation framework for retrieval metrics, answer quality, and reproducible reports."""

from app.evaluation.answer_metrics import (
    compute_answer_relevance,
    compute_citation_correctness,
    compute_context_relevance,
    compute_faithfulness,
    evaluate_no_answer,
)
from app.evaluation.dataset import (
    DEFAULT_EVAL_DOCUMENTS,
    build_default_eval_dataset,
    load_eval_dataset,
    save_eval_dataset,
)
from app.evaluation.evaluator import evaluate_rag_system
from app.evaluation.retrieval_metrics import (
    hit_rate_at_k,
    ndcg_at_k,
    precision_at_k,
    recall_at_k,
    reciprocal_rank,
)

__all__ = [
    "DEFAULT_EVAL_DOCUMENTS",
    "build_default_eval_dataset",
    "compute_answer_relevance",
    "compute_citation_correctness",
    "compute_context_relevance",
    "compute_faithfulness",
    "evaluate_no_answer",
    "evaluate_rag_system",
    "hit_rate_at_k",
    "load_eval_dataset",
    "ndcg_at_k",
    "precision_at_k",
    "recall_at_k",
    "reciprocal_rank",
    "save_eval_dataset",
]
