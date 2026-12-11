"""Lightweight thread-safe operational monitoring and latency tracking."""

from __future__ import annotations

import threading
import time
from collections import deque

from app.schemas import MetricsSummaryResponse


class MetricsRegistry:
    """Tracks request counts, component latencies, and error totals without storing private payloads."""

    def __init__(self, max_samples: int = 200) -> None:
        self._started_at = time.monotonic()
        self._lock = threading.Lock()
        self._total_requests = 0
        self._total_uploads = 0
        self._total_indexing_runs = 0
        self._total_searches = 0
        self._total_chat_requests = 0
        self._auth_failures = 0
        self._error_count = 0
        self._retrieval_latencies: deque[float] = deque(maxlen=max_samples)
        self._reranking_latencies: deque[float] = deque(maxlen=max_samples)
        self._llm_latencies: deque[float] = deque(maxlen=max_samples)

    def inc_request(self) -> None:
        with self._lock:
            self._total_requests += 1

    def inc_upload(self) -> None:
        with self._lock:
            self._total_uploads += 1

    def inc_indexing(self) -> None:
        with self._lock:
            self._total_indexing_runs += 1

    def inc_search(self, retrieval_ms: float = 0.0, rerank_ms: float = 0.0) -> None:
        with self._lock:
            self._total_searches += 1
            if retrieval_ms > 0:
                self._retrieval_latencies.append(retrieval_ms)
            if rerank_ms > 0:
                self._reranking_latencies.append(rerank_ms)

    def inc_chat(
        self,
        retrieval_ms: float = 0.0,
        rerank_ms: float = 0.0,
        llm_ms: float = 0.0,
    ) -> None:
        with self._lock:
            self._total_chat_requests += 1
            if retrieval_ms > 0:
                self._retrieval_latencies.append(retrieval_ms)
            if rerank_ms > 0:
                self._reranking_latencies.append(rerank_ms)
            if llm_ms > 0:
                self._llm_latencies.append(llm_ms)

    def inc_auth_failure(self) -> None:
        with self._lock:
            self._auth_failures += 1

    def inc_error(self) -> None:
        with self._lock:
            self._error_count += 1

    @staticmethod
    def _avg(samples: deque[float]) -> float:
        if not samples:
            return 0.0
        return round(sum(samples) / len(samples), 2)

    def snapshot(self) -> MetricsSummaryResponse:
        with self._lock:
            return MetricsSummaryResponse(
                uptime_seconds=round(time.monotonic() - self._started_at, 2),
                total_requests=self._total_requests,
                total_uploads=self._total_uploads,
                total_indexing_runs=self._total_indexing_runs,
                total_searches=self._total_searches,
                total_chat_requests=self._total_chat_requests,
                avg_retrieval_latency_ms=self._avg(self._retrieval_latencies),
                avg_reranking_latency_ms=self._avg(self._reranking_latencies),
                avg_llm_latency_ms=self._avg(self._llm_latencies),
                auth_failures=self._auth_failures,
                error_count=self._error_count,
            )


metrics_registry = MetricsRegistry()
