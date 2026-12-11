"""Automated tests for local Sentence Transformers embedding generation."""

from __future__ import annotations

import numpy as np
import pytest

from app.rag.embeddings import EmbeddingError, EmbeddingService, _get_cached_sentence_transformer


class _FakeModel:
    """Deterministic fake SentenceTransformer for fast unit tests."""

    def __init__(self, dim: int = 384) -> None:
        self.dim = dim
        self.calls: list[tuple[list[str], int, bool]] = []

    def get_sentence_embedding_dimension(self) -> int:
        return self.dim

    def encode(
        self,
        sentences: list[str],
        batch_size: int = 32,
        normalize_embeddings: bool = True,
        convert_to_numpy: bool = True,
        show_progress_bar: bool = False,
    ) -> np.ndarray:
        self.calls.append((list(sentences), batch_size, normalize_embeddings))
        rng = np.random.default_rng(42)
        vecs = rng.normal(size=(len(sentences), self.dim)).astype(np.float32)
        if normalize_embeddings:
            norms = np.linalg.norm(vecs, axis=1, keepdims=True)
            vecs = vecs / np.maximum(norms, 1e-12)
        return vecs


def test_embed_texts_batch_and_dimension() -> None:
    fake = _FakeModel(dim=384)
    svc = EmbeddingService(expected_dimension=384, batch_size=16, model=fake)

    vectors = svc.embed_texts(["First chunk", "Second chunk", "Third chunk"])
    assert isinstance(vectors, np.ndarray)
    assert vectors.shape == (3, 384)
    assert vectors.dtype == np.float32
    assert len(fake.calls) == 1
    assert fake.calls[0][1] == 16
    norms = np.linalg.norm(vectors, axis=1)
    assert np.allclose(norms, 1.0, atol=1e-5)


def test_embed_texts_empty_list_and_empty_string_handling() -> None:
    svc = EmbeddingService(expected_dimension=384, model=_FakeModel(dim=384))

    empty_arr = svc.embed_texts([])
    assert empty_arr.shape == (0, 384)

    with pytest.raises(ValueError):
        svc.embed_texts(["valid chunk", "   "])

    with pytest.raises(ValueError):
        svc.embed_query("")

    with pytest.raises(ValueError):
        svc.embed_query("   \t\n  ")


def test_embed_query_returns_1d_unit_vector() -> None:
    svc = EmbeddingService(expected_dimension=384, model=_FakeModel(dim=384))
    vec = svc.embed_query("What is supervised learning?")
    assert vec.shape == (384,)
    assert np.isclose(np.linalg.norm(vec), 1.0, atol=1e-5)


def test_dimension_mismatch_raises_embedding_error() -> None:
    svc = EmbeddingService(expected_dimension=384, model=_FakeModel(dim=128))
    with pytest.raises(EmbeddingError, match="dimension"):
        svc.embed_texts(["Hello"])


def test_real_sentence_transformer_model_reuse_and_semantics() -> None:
    """Smoke test using the real local all-MiniLM-L6-v2 model and singleton caching."""
    m1 = _get_cached_sentence_transformer("sentence-transformers/all-MiniLM-L6-v2", "cpu")
    m2 = _get_cached_sentence_transformer("sentence-transformers/all-MiniLM-L6-v2", "cpu")
    assert m1 is m2

    svc = EmbeddingService(
        model_name="sentence-transformers/all-MiniLM-L6-v2",
        expected_dimension=384,
        batch_size=32,
        device="cpu",
    )
    query_vec = svc.embed_query("What is supervised learning?")
    doc_vecs = svc.embed_texts(
        [
            "Supervised learning trains models on labeled input-output datasets.",
            "Sourdough bread baking requires flour, water, salt, and fermentation.",
        ]
    )

    assert query_vec.shape == (384,)
    assert doc_vecs.shape == (2, 384)
    # Cosine similarity (dot product of normalized vectors) should rank ML higher than baking
    sim_ml = float(np.dot(query_vec, doc_vecs[0]))
    sim_bread = float(np.dot(query_vec, doc_vecs[1]))
    assert sim_ml > sim_bread
