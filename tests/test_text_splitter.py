"""Automated tests for paragraph-aware text chunking and metadata preservation."""

from __future__ import annotations

import pytest

from app.ingestion.text_splitter import chunk_extraction_results, split_text
from app.schemas import ExtractionResult


def test_split_short_text_single_chunk() -> None:
    text = "Short document content that fits comfortably inside one chunk."
    chunks = split_text(text, chunk_size=1000, chunk_overlap=150)
    assert chunks == [text]


def test_split_empty_text_returns_empty_list() -> None:
    assert split_text("", chunk_size=1000, chunk_overlap=150) == []
    assert split_text("   \n\n  ", chunk_size=1000, chunk_overlap=150) == []


def test_split_long_text_with_overlap_and_no_missing_words() -> None:
    sentences = [f"Sentence number {i:03d} carries unique token T{i:03d}." for i in range(60)]
    text = " ".join(sentences)

    chunks = split_text(text, chunk_size=300, chunk_overlap=60)
    assert len(chunks) > 5
    assert all(len(chunk) <= 300 for chunk in chunks)

    # Every sentence token must be present in at least one chunk (no silent data loss)
    joined_all = "\n".join(chunks)
    for i in range(60):
        assert f"T{i:03d}." in joined_all

    # Consecutive chunks should share overlapping content
    overlap_found = any(
        chunks[idx][-20:].split()[-1] in chunks[idx + 1]
        for idx in range(len(chunks) - 1)
    )
    assert overlap_found


def test_split_preserves_paragraph_boundaries_and_long_paragraphs() -> None:
    p1 = "First paragraph with important context."
    p2 = "Second paragraph " + " ".join(f"word{i}" for i in range(80))
    p3 = "Third short paragraph at the end."
    text = f"{p1}\n\n{p2}\n\n{p3}"

    chunks = split_text(text, chunk_size=200, chunk_overlap=30)
    assert len(chunks) >= 3
    assert all(len(c) <= 200 for c in chunks)
    joined = "\n".join(chunks)
    assert p1 in joined
    assert p3 in joined
    assert "word0" in joined
    assert "word79" in joined


def test_configurable_chunk_size_and_validation() -> None:
    text = " ".join(f"item{i}" for i in range(100))
    small_chunks = split_text(text, chunk_size=120, chunk_overlap=20)
    large_chunks = split_text(text, chunk_size=400, chunk_overlap=50)

    assert len(small_chunks) > len(large_chunks)
    assert all(len(c) <= 120 for c in small_chunks)
    assert all(len(c) <= 400 for c in large_chunks)

    with pytest.raises(ValueError):
        split_text(text, chunk_size=100, chunk_overlap=100)
    with pytest.raises(ValueError):
        split_text(text, chunk_size=0, chunk_overlap=0)


def test_chunk_extraction_results_preserves_source_metadata() -> None:
    segments = [
        ExtractionResult(
            document_id="abc123",
            document_name="annual_report.pdf",
            file_type="pdf",
            extracted_text="Page one content. " * 20,
            page_number=1,
            extraction_status="success",
        ),
        ExtractionResult(
            document_id="abc123",
            document_name="annual_report.pdf",
            file_type="pdf",
            extracted_text="Page two content. " * 20,
            page_number=2,
            extraction_status="success",
        ),
    ]

    chunks = chunk_extraction_results(segments, chunk_size=150, chunk_overlap=30)
    assert len(chunks) >= 4
    assert [c.chunk_index for c in chunks] == list(range(len(chunks)))
    assert all(c.document_id == "abc123" for c in chunks)
    assert all(c.document_name == "annual_report.pdf" for c in chunks)
    assert all(c.file_type == "pdf" for c in chunks)
    assert any(c.page_number == 1 for c in chunks)
    assert any(c.page_number == 2 for c in chunks)
    assert len({c.chunk_id for c in chunks}) == len(chunks)
