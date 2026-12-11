"""Optional local Cross-Encoder reranking stage for retrieved candidate chunks."""

from __future__ import annotations

import logging
import threading
from typing import Optional, Sequence

from app.config import Settings
from app.rag.embeddings import resolve_embedding_device
from app.schemas import SearchResultItem

logger = logging.getLogger(__name__)

_RERANKER_LOCK = threading.Lock()
_RERANKER_MODEL_CACHE: dict[tuple[str, str], object] = {}


def _get_cached_cross_encoder(model_name: str, device: str):
    """Load and cache CrossEncoder once per (model_name, device)."""
    cache_key = (model_name, device)
    cached = _RERANKER_MODEL_CACHE.get(cache_key)
    if cached is not None:
        return cached

    with _RERANKER_LOCK:
        cached = _RERANKER_MODEL_CACHE.get(cache_key)
        if cached is not None:
            return cached

        from sentence_transformers import CrossEncoder

        logger.info("Loading CrossEncoder reranker '%s' on device '%s'...", model_name, device)
        model = CrossEncoder(model_name, device=device)
        _RERANKER_MODEL_CACHE[cache_key] = model
        logger.info("CrossEncoder reranker '%s' loaded and cached.", model_name)
        return model


class CrossEncoderReranker:
    """
    Reranks retrieved (query, chunk_text) pairs using cross-encoder/ms-marco-MiniLM-L-6-v2.

    Note: Cross-encoder scores are unbounded relevance logits used for relative ordering,
    not calibrated probabilities or factual confidence guarantees.
    """

    def __init__(
        self,
        model_name: str = "cross-encoder/ms-marco-MiniLM-L-6-v2",
        batch_size: int = 16,
        device: str = "cpu",
        enable_cuda: bool = False,
        model: Optional[object] = None,
    ) -> None:
        self.model_name = model_name.strip()
        self.batch_size = max(1, int(batch_size))
        self.device = resolve_embedding_device(device, enable_cuda=enable_cuda)
        self._injected_model = model

    def _get_model(self):
        if self._injected_model is not None:
            return self._injected_model
        return _get_cached_cross_encoder(self.model_name, self.device)

    def rerank(
        self,
        query: str,
        candidates: Sequence[SearchResultItem],
        top_k: int = 5,
    ) -> tuple[list[SearchResultItem], bool]:
        """
        Score and sort candidates by cross-encoder relevance descending.

        Returns (reranked_items, reranked_flag). Falls back gracefully to input order
        if model loading or scoring fails.
        """
        candidate_list = list(candidates)
        if not candidate_list or not query or not query.strip():
            return candidate_list[:top_k], False

        try:
            model = self._get_model()
            pairs = [(query.strip(), item.chunk_text) for item in candidate_list]
            scores = model.predict(pairs, batch_size=self.batch_size, show_progress_bar=False)
        except Exception as exc:
            logger.warning(
                "Reranker '%s' unavailable or failed (%s); falling back to initial ranking.",
                self.model_name,
                exc,
            )
            return candidate_list[:top_k], False

        scored_items: list[SearchResultItem] = []
        for item, score in zip(candidate_list, scores):
            scored_items.append(item.model_copy(update={"reranker_score": round(float(score), 6)}))

        scored_items.sort(key=lambda x: float(x.reranker_score or 0.0), reverse=True)
        return scored_items[:top_k], True


_SERVICE_LOCK = threading.Lock()
_SERVICE_CACHE: dict[tuple[str, int, str, bool], CrossEncoderReranker] = {}


def get_reranker(settings: Settings) -> CrossEncoderReranker:
    """Return a cached CrossEncoderReranker configured from Settings."""
    key = (
        settings.reranker_model_name,
        settings.reranker_batch_size,
        settings.embedding_device,
        settings.enable_cuda,
    )
    svc = _SERVICE_CACHE.get(key)
    if svc is not None:
        return svc

    with _SERVICE_LOCK:
        svc = _SERVICE_CACHE.get(key)
        if svc is None:
            svc = CrossEncoderReranker(
                model_name=settings.reranker_model_name,
                batch_size=settings.reranker_batch_size,
                device=settings.embedding_device,
                enable_cuda=settings.enable_cuda,
            )
            _SERVICE_CACHE[key] = svc
        return svc
