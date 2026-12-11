"""Local Sentence Transformers embedding service for DocuMind AI."""

from __future__ import annotations

import logging
import threading
from typing import Optional, Sequence

import numpy as np

from app.config import Settings

logger = logging.getLogger(__name__)

_MODEL_LOCK = threading.Lock()
_MODEL_CACHE: dict[tuple[str, str], object] = {}


class EmbeddingError(Exception):
    """Raised when embedding model loading or vector generation fails."""


def resolve_embedding_device(requested_device: str = "cpu", enable_cuda: bool = False) -> str:
    """
    Resolve the execution device safely.

    Uses CPU by default for predictable compatibility. Uses CUDA only when
    explicitly enabled (enable_cuda=True or device in {'cuda', 'auto'}) and available.
    """
    normalized = (requested_device or "cpu").strip().lower()
    if not enable_cuda and normalized == "cpu":
        return "cpu"

    if enable_cuda or normalized in {"cuda", "auto"}:
        try:
            import torch

            if torch.cuda.is_available():
                return "cuda"
        except Exception as exc:
            logger.warning("CUDA availability check failed (%s); falling back to CPU.", exc)

        if normalized == "cuda":
            logger.warning("CUDA was requested but is unavailable; falling back to CPU.")

    return "cpu"


def _get_cached_sentence_transformer(model_name: str, device: str):
    """Load and cache SentenceTransformer once per (model_name, device)."""
    cache_key = (model_name, device)
    cached = _MODEL_CACHE.get(cache_key)
    if cached is not None:
        return cached

    with _MODEL_LOCK:
        cached = _MODEL_CACHE.get(cache_key)
        if cached is not None:
            return cached

        try:
            from sentence_transformers import SentenceTransformer

            logger.info("Loading embedding model '%s' on device '%s'...", model_name, device)
            model = SentenceTransformer(model_name, device=device)
            _MODEL_CACHE[cache_key] = model
            logger.info("Embedding model '%s' loaded and cached.", model_name)
            return model
        except Exception as exc:
            logger.exception("Failed to load embedding model '%s': %s", model_name, exc)
            raise EmbeddingError(f"Failed to load embedding model '{model_name}': {exc}") from exc


class EmbeddingService:
    """Generates normalized dense vector embeddings using a local SentenceTransformer model."""

    def __init__(
        self,
        model_name: str = "sentence-transformers/all-MiniLM-L6-v2",
        expected_dimension: int = 384,
        batch_size: int = 32,
        device: str = "cpu",
        enable_cuda: bool = False,
        model: Optional[object] = None,
    ) -> None:
        if not model_name or not model_name.strip():
            raise ValueError("model_name must not be empty.")
        if expected_dimension <= 0:
            raise ValueError(f"expected_dimension must be positive, got {expected_dimension}.")
        if batch_size <= 0:
            raise ValueError(f"batch_size must be positive, got {batch_size}.")

        self.model_name = model_name.strip()
        self.expected_dimension = expected_dimension
        self.batch_size = batch_size
        self.device = resolve_embedding_device(device, enable_cuda=enable_cuda)
        self._injected_model = model

    @property
    def model(self):
        """Return the cached (or injected) SentenceTransformer model instance."""
        if self._injected_model is not None:
            return self._injected_model
        return _get_cached_sentence_transformer(self.model_name, self.device)

    def _validate_vectors(self, vectors: np.ndarray, expected_count: int) -> np.ndarray:
        """Validate embedding array shape, dtype, finite values, and dimension."""
        arr = np.asarray(vectors, dtype=np.float32)
        if arr.ndim == 1 and expected_count == 1:
            arr = arr.reshape(1, -1)

        if arr.ndim != 2:
            raise EmbeddingError(f"Expected 2D embedding array, got {arr.ndim}D shape {arr.shape}.")

        if arr.shape != (expected_count, self.expected_dimension):
            raise EmbeddingError(
                f"Embedding dimension mismatch: expected ({expected_count}, {self.expected_dimension}), "
                f"got {arr.shape}."
            )

        if not np.all(np.isfinite(arr)):
            raise EmbeddingError("Generated embeddings contain NaN or infinite values.")

        return arr

    def embed_texts(
        self,
        texts: Sequence[str],
        batch_size: Optional[int] = None,
        normalize: bool = True,
    ) -> np.ndarray:
        """
        Convert a sequence of non-empty text chunks into normalized NumPy embeddings.

        Returns a float32 NumPy array with shape (len(texts), expected_dimension).
        """
        if texts is None:
            raise ValueError("texts must not be None.")

        text_list = list(texts)
        if not text_list:
            return np.empty((0, self.expected_dimension), dtype=np.float32)

        cleaned_inputs: list[str] = []
        for idx, item in enumerate(text_list):
            if not isinstance(item, str) or not item.strip():
                raise ValueError(f"Cannot generate embedding for empty text at index {idx}.")
            cleaned_inputs.append(item.strip())

        effective_batch_size = batch_size if batch_size is not None else self.batch_size
        if effective_batch_size <= 0:
            raise ValueError(f"batch_size must be positive, got {effective_batch_size}.")

        model = self.model
        model_dim_fn = getattr(model, "get_embedding_dimension", None) or getattr(
            model, "get_sentence_embedding_dimension", None
        )
        if callable(model_dim_fn):
            model_dim = model_dim_fn()
            if model_dim is not None and int(model_dim) != self.expected_dimension:
                raise EmbeddingError(
                    f"Model '{self.model_name}' produces dimension {model_dim}, "
                    f"expected {self.expected_dimension}."
                )

        try:
            raw_vectors = model.encode(
                cleaned_inputs,
                batch_size=effective_batch_size,
                normalize_embeddings=normalize,
                convert_to_numpy=True,
                show_progress_bar=False,
            )
        except Exception as exc:
            logger.exception("Batch embedding generation failed: %s", exc)
            raise EmbeddingError(f"Failed to generate embeddings: {exc}") from exc

        return self._validate_vectors(raw_vectors, expected_count=len(cleaned_inputs))

    def embed_query(self, query: str, normalize: bool = True) -> np.ndarray:
        """
        Convert a single search query into a 1D float32 embedding vector of shape (expected_dimension,).
        """
        if not isinstance(query, str) or not query.strip():
            raise ValueError("Search query must not be empty.")

        matrix = self.embed_texts([query.strip()], batch_size=1, normalize=normalize)
        return matrix[0]


_SERVICE_LOCK = threading.Lock()
_SERVICE_CACHE: dict[tuple[str, int, int, str, bool], EmbeddingService] = {}


def get_embedding_service(settings: Settings) -> EmbeddingService:
    """Return a reusable EmbeddingService instance for the given settings."""
    key = (
        settings.embedding_model_name,
        settings.embedding_dimension,
        settings.embedding_batch_size,
        settings.embedding_device,
        settings.enable_cuda,
    )
    service = _SERVICE_CACHE.get(key)
    if service is not None:
        return service

    with _SERVICE_LOCK:
        service = _SERVICE_CACHE.get(key)
        if service is None:
            service = EmbeddingService(
                model_name=settings.embedding_model_name,
                expected_dimension=settings.embedding_dimension,
                batch_size=settings.embedding_batch_size,
                device=settings.embedding_device,
                enable_cuda=settings.enable_cuda,
            )
            _SERVICE_CACHE[key] = service
        return service
