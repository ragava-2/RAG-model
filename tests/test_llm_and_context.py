"""Automated tests for Groq LLM service and RAG context builder."""

from __future__ import annotations

from types import SimpleNamespace

import groq
import httpx
import pytest

from app.rag.context_builder import build_context
from app.rag.llm import (
    GroqLLMService,
    LLMAuthenticationError,
    LLMModelUnavailableError,
    LLMRateLimitError,
    LLMTimeoutError,
    MissingAPIKeyError,
    _get_cached_groq_client,
)
from app.schemas import SearchResultItem


def _make_httpx_request() -> httpx.Request:
    return httpx.Request("POST", "https://api.groq.com/openai/v1/chat/completions")


def _make_httpx_response(status_code: int) -> httpx.Response:
    return httpx.Response(status_code=status_code, request=_make_httpx_request())


class _SuccessCompletions:
    def __init__(self, text: str = "Grounded answer.") -> None:
        self.text = text
        self.calls: list[dict] = []

    def create(self, **kwargs):
        self.calls.append(kwargs)
        return SimpleNamespace(
            choices=[SimpleNamespace(message=SimpleNamespace(content=self.text))],
            usage=SimpleNamespace(prompt_tokens=42, completion_tokens=15),
        )


class _ErrorCompletions:
    def __init__(self, exc: Exception) -> None:
        self.exc = exc

    def create(self, **kwargs):
        raise self.exc


# ---------------------------------------------------------------------------
# A. Groq LLM Service Tests
# ---------------------------------------------------------------------------
def test_groq_client_initialization_and_reuse() -> None:
    c1 = _get_cached_groq_client("gsk_dummy_test_key_1", 30.0)
    c2 = _get_cached_groq_client("gsk_dummy_test_key_1", 30.0)
    assert c1 is c2


def test_groq_missing_api_key_raises_error() -> None:
    svc = GroqLLMService(api_key=None, model="openai/gpt-oss-120b")
    assert svc.is_configured is False
    with pytest.raises(MissingAPIKeyError):
        svc.generate_answer("System prompt", "User prompt")

    placeholder_svc = GroqLLMService(api_key="your_actual_groq_api_key")
    assert placeholder_svc.is_configured is False
    with pytest.raises(MissingAPIKeyError):
        placeholder_svc.generate_answer("System prompt", "User prompt")


def test_groq_successful_mocked_response_and_empty_input() -> None:
    completions = _SuccessCompletions("Supervised learning trains on labeled data.")
    fake_client = SimpleNamespace(chat=SimpleNamespace(completions=completions))
    svc = GroqLLMService(
        api_key="gsk_test",
        model="openai/gpt-oss-120b",
        temperature=0.2,
        max_tokens=512,
        client=fake_client,
    )

    answer = svc.generate_answer(
        system_prompt="Answer using context.",
        user_prompt="What is supervised learning?",
        history_messages=[
            {"role": "user", "content": "Hi"},
            {"role": "assistant", "content": "Hello"},
        ],
    )
    assert answer == "Supervised learning trains on labeled data."
    assert len(completions.calls) == 1
    sent = completions.calls[0]
    assert sent["model"] == "openai/gpt-oss-120b"
    assert sent["temperature"] == 0.2
    assert sent["max_tokens"] == 512
    assert len(sent["messages"]) == 4

    with pytest.raises(ValueError):
        svc.generate_answer("", "Valid user prompt")
    with pytest.raises(ValueError):
        svc.generate_answer("Valid system prompt", "   ")


def test_groq_error_mappings() -> None:
    def _svc_with_error(exc: Exception) -> GroqLLMService:
        fake = SimpleNamespace(chat=SimpleNamespace(completions=_ErrorCompletions(exc)))
        return GroqLLMService(api_key="gsk_test", model="bad-model", client=fake)

    with pytest.raises(LLMRateLimitError):
        _svc_with_error(
            groq.RateLimitError("rate limit", response=_make_httpx_response(429), body=None)
        ).generate_answer("sys", "usr")

    with pytest.raises(LLMAuthenticationError):
        _svc_with_error(
            groq.AuthenticationError("bad key", response=_make_httpx_response(401), body=None)
        ).generate_answer("sys", "usr")

    with pytest.raises(LLMTimeoutError):
        _svc_with_error(groq.APITimeoutError(request=_make_httpx_request())).generate_answer("sys", "usr")

    with pytest.raises(LLMModelUnavailableError):
        _svc_with_error(
            groq.NotFoundError("model not found", response=_make_httpx_response(404), body=None)
        ).generate_answer("sys", "usr")


# ---------------------------------------------------------------------------
# B. Context Builder Tests
# ---------------------------------------------------------------------------
def test_context_builder_preserves_metadata_and_deduplicates() -> None:
    chunks = [
        SearchResultItem(
            chunk_id="doc1_chunk_0",
            document_id="a" * 32,
            document_name="Machine_Learning.pdf",
            file_type="pdf",
            chunk_index=0,
            chunk_text="Supervised learning uses labeled training data.",
            page_number=5,
            cosine_distance=0.25,
        ),
        SearchResultItem(
            chunk_id="doc1_chunk_0",  # duplicate chunk_id
            document_id="a" * 32,
            document_name="Machine_Learning.pdf",
            file_type="pdf",
            chunk_index=0,
            chunk_text="Supervised learning uses labeled training data.",
            page_number=5,
            cosine_distance=0.25,
        ),
        SearchResultItem(
            chunk_id="doc2_chunk_2",
            document_id="b" * 32,
            document_name="Deep_Learning.xlsx",
            file_type="xlsx",
            chunk_index=2,
            chunk_text="Neural networks learn hierarchical representations.",
            sheet_name="Architectures",
            cosine_distance=0.41,
        ),
    ]

    built = build_context(chunks, max_context_chars=5000)
    assert built.used_chunks == 2
    assert len(built.sources) == 2
    assert "Machine_Learning.pdf" in built.context_text
    assert "Page: 5" in built.context_text
    assert "Deep_Learning.xlsx" in built.context_text
    assert "Worksheet: Architectures" in built.context_text
    assert built.sources[0].chunk_id == "doc1_chunk_0"
    assert built.sources[1].sheet_name == "Architectures"


def test_context_builder_respects_size_limit_and_empty_input() -> None:
    empty = build_context([], max_context_chars=1000)
    assert empty.used_chunks == 0
    assert empty.context_text == ""
    assert empty.sources == []

    chunks = [
        SearchResultItem(
            chunk_id=f"doc1_chunk_{i}",
            document_id="c" * 32,
            document_name="Long_Report.txt",
            file_type="txt",
            chunk_index=i,
            chunk_text=f"Chunk {i} content " + ("word " * 80),
            cosine_distance=0.1 * (i + 1),
        )
        for i in range(4)
    ]

    built = build_context(chunks, max_context_chars=650)
    assert len(built.context_text) <= 650
    assert built.used_chunks == 1
    assert len(built.sources) == 1
    assert "Document: Long_Report.txt" in built.context_text
    assert "Chunk ID: doc1_chunk_0" in built.context_text
