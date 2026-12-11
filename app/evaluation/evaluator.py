"""End-to-end RAG evaluator computing retrieval metrics, answer quality, and latencies."""

from __future__ import annotations

import time
import uuid
from datetime import datetime, timezone
from typing import Optional, Sequence

from app.config import Settings
from app.evaluation.answer_metrics import (
    compute_answer_relevance,
    compute_citation_correctness,
    compute_context_relevance,
    compute_faithfulness,
    evaluate_no_answer,
)
from app.evaluation.dataset import build_default_eval_dataset
from app.evaluation.retrieval_metrics import (
    hit_rate_at_k,
    ndcg_at_k,
    precision_at_k,
    recall_at_k,
    reciprocal_rank,
)
from app.rag.bm25_store import BM25KeywordSearcher
from app.rag.chat_memory import ChatMemoryStore
from app.rag.embeddings import EmbeddingService
from app.rag.llm import GroqLLMService
from app.rag.pipeline import answer_question
from app.rag.reranker import CrossEncoderReranker
from app.rag.retrieval_service import search_documents
from app.rag.vector_store import ChromaVectorStore
from app.schemas import EvalCase, EvalCaseResult, EvaluationReport


def evaluate_rag_system(
    settings: Settings,
    cases: Optional[Sequence[EvalCase]] = None,
    dataset_name: str = "documind_default_eval",
    top_k: int = 5,
    owner_id: Optional[str] = None,
    embedding_service: Optional[EmbeddingService] = None,
    vector_store: Optional[ChromaVectorStore] = None,
    llm_service: Optional[GroqLLMService] = None,
    memory_store: Optional[ChatMemoryStore] = None,
    reranker: Optional[CrossEncoderReranker] = None,
    bm25_searcher: Optional[BM25KeywordSearcher] = None,
    save_report: bool = True,
) -> EvaluationReport:
    """
    Evaluate retrieval and end-to-end answer quality across a ground-truth dataset.

    Distinguishes objective retrieval metrics from heuristic lexical answer metrics and
    documents evaluation limitations explicitly in the returned report.
    """
    eval_cases = list(cases) if cases is not None else build_default_eval_dataset()
    conv_by_case: dict[str, str] = {}
    case_results: list[EvalCaseResult] = []

    retrieval_mode = "hybrid" if settings.hybrid_search_enabled else "dense"
    any_reranked = False

    for case in eval_cases:
        conv_id: Optional[str] = None
        if case.conversation_followup_from and case.conversation_followup_from in conv_by_case:
            conv_id = conv_by_case[case.conversation_followup_from]

        # 1. Measure standalone retrieval quality
        t_ret = time.perf_counter()
        search_resp = search_documents(
            query=case.question,
            settings=settings,
            top_k=top_k,
            owner_id=owner_id,
            embedding_service=embedding_service,
            vector_store=vector_store,
            reranker=reranker,
            bm25_searcher=bm25_searcher,
        )
        ret_ms = round((time.perf_counter() - t_ret) * 1000.0, 2)
        if search_resp.reranked:
            any_reranked = True

        retrieved_docs = [item.document_name for item in search_resp.results]
        retrieved_chunk_ids = [item.chunk_id for item in search_resp.results]
        retrieved_texts = [item.chunk_text for item in search_resp.results]

        # Match against expected chunk IDs when specified, else expected document names
        if case.expected_chunk_ids:
            ret_metric = precision_at_k(retrieved_chunk_ids, case.expected_chunk_ids, top_k)
            rec_metric = recall_at_k(retrieved_chunk_ids, case.expected_chunk_ids, top_k)
            mrr_metric = reciprocal_rank(retrieved_chunk_ids, case.expected_chunk_ids)
            hit_metric = hit_rate_at_k(retrieved_chunk_ids, case.expected_chunk_ids, top_k)
            ndcg_metric = ndcg_at_k(retrieved_chunk_ids, case.expected_chunk_ids, top_k)
        elif case.expected_document_names:
            ret_metric = precision_at_k(retrieved_docs, case.expected_document_names, top_k)
            rec_metric = recall_at_k(retrieved_docs, case.expected_document_names, top_k)
            mrr_metric = reciprocal_rank(retrieved_docs, case.expected_document_names)
            hit_metric = hit_rate_at_k(retrieved_docs, case.expected_document_names, top_k)
            ndcg_metric = ndcg_at_k(retrieved_docs, case.expected_document_names, top_k)
        else:
            ret_metric = rec_metric = mrr_metric = hit_metric = ndcg_metric = 1.0 if not case.answerable else 0.0

        # 2. Measure end-to-end RAG answer generation
        t_ans = time.perf_counter()
        failure_reason: Optional[str] = None
        try:
            chat_resp = answer_question(
                question=case.question,
                settings=settings,
                conversation_id=conv_id,
                top_k=top_k,
                owner_id=owner_id,
                embedding_service=embedding_service,
                vector_store=vector_store,
                llm_service=llm_service,
                memory_store=memory_store,
                reranker=reranker,
                bm25_searcher=bm25_searcher,
            )
            conv_by_case[case.case_id] = chat_resp.conversation_id
            ans_ms = round((time.perf_counter() - t_ans) * 1000.0, 2)
            generated_status = chat_resp.status
            answer_text = chat_resp.answer
            cited_sources = chat_resp.sources
        except Exception as exc:
            ans_ms = round((time.perf_counter() - t_ans) * 1000.0, 2)
            generated_status = "error"
            answer_text = ""
            cited_sources = []
            failure_reason = str(exc)

        no_ans_ok = evaluate_no_answer(case.answerable, generated_status)
        if case.answerable:
            ans_rel = compute_answer_relevance(case.question, answer_text, case.reference_answer)
            faith = compute_faithfulness(answer_text, retrieved_texts)
            ctx_rel = compute_context_relevance(case.question, retrieved_texts)
            cite_corr = compute_citation_correctness(
                cited_sources=cited_sources,
                expected_doc_names=case.expected_document_names,
                retrieved_chunk_ids=[s.chunk_id for s in cited_sources] or retrieved_chunk_ids,
                expected_page_number=case.expected_page_number,
            )
            case_passed = no_ans_ok and (cite_corr >= 0.5) and (hit_metric > 0.0 or conv_id is not None)
        else:
            ans_rel = 1.0 if no_ans_ok else 0.0
            faith = 1.0 if no_ans_ok else 0.0
            ctx_rel = 1.0 if no_ans_ok else 0.0
            cite_corr = 1.0 if (no_ans_ok and not cited_sources) else 0.0
            case_passed = no_ans_ok

        if not case_passed and failure_reason is None:
            failure_reason = (
                f"Expected answerable={case.answerable}, got status={generated_status}; "
                f"expected_docs={case.expected_document_names}, retrieved={retrieved_docs}."
            )

        case_results.append(
            EvalCaseResult(
                case_id=case.case_id,
                question=case.question,
                answerable=case.answerable,
                passed=case_passed,
                retrieved_documents=retrieved_docs,
                retrieved_chunk_ids=retrieved_chunk_ids,
                precision_at_k=ret_metric,
                recall_at_k=rec_metric,
                reciprocal_rank=mrr_metric,
                hit_at_k=hit_metric,
                ndcg_at_k=ndcg_metric,
                answer_relevance=ans_rel,
                faithfulness=faith,
                citation_correctness=cite_corr,
                context_relevance=ctx_rel,
                no_answer_correct=no_ans_ok,
                retrieval_latency_ms=ret_ms,
                answer_latency_ms=ans_ms,
                generated_status=generated_status,
                failure_reason=failure_reason,
            )
        )

    n = len(case_results) or 1
    answerable_results = [r for r in case_results if r.answerable]
    unanswerable_results = [r for r in case_results if not r.answerable]
    failed_cases = [r for r in case_results if not r.passed]

    def _mean(vals: Sequence[float]) -> float:
        return round(sum(vals) / len(vals), 4) if vals else 0.0

    report = EvaluationReport(
        report_id=uuid.uuid4().hex[:12],
        generated_at=datetime.now(timezone.utc),
        dataset_name=dataset_name,
        dataset_size=len(case_results),
        top_k=top_k,
        retrieval_mode=retrieval_mode,
        reranked=any_reranked,
        mean_precision_at_k=_mean([r.precision_at_k for r in answerable_results]),
        mean_recall_at_k=_mean([r.recall_at_k for r in answerable_results]),
        mrr=_mean([r.reciprocal_rank for r in answerable_results]),
        mean_hit_rate_at_k=_mean([r.hit_at_k for r in answerable_results]),
        mean_ndcg_at_k=_mean([r.ndcg_at_k for r in answerable_results]),
        mean_answer_relevance=_mean([r.answer_relevance for r in answerable_results]),
        mean_faithfulness=_mean([r.faithfulness for r in answerable_results]),
        mean_citation_correctness=_mean([r.citation_correctness for r in answerable_results]),
        mean_context_relevance=_mean([r.context_relevance for r in answerable_results]),
        no_answer_accuracy=_mean(
            [1.0 if r.no_answer_correct else 0.0 for r in unanswerable_results]
        )
        if unanswerable_results
        else 1.0,
        avg_retrieval_latency_ms=round(sum(r.retrieval_latency_ms for r in case_results) / n, 2),
        avg_answer_latency_ms=round(sum(r.answer_latency_ms for r in case_results) / n, 2),
        failed_cases=failed_cases,
        case_results=case_results,
        limitations=[
            "Automated answer relevance and faithfulness rely on lexical token overlap and do not replace human factual review.",
            "Small benchmark datasets have higher metric variance; expand ground-truth cases for domain-specific production tuning.",
            "Mocked LLM runs validate pipeline behavior and citation wiring, not real LLM reasoning quality.",
        ],
    )

    if save_report:
        settings.ensure_directories()
        report_path = settings.eval_reports_dir / f"eval_report_{report.report_id}.json"
        report_path.write_text(report.model_dump_json(indent=2), encoding="utf-8")

    return report
