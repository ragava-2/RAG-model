"""Automated tests for text normalization and cleaning."""

from __future__ import annotations

from app.ingestion.text_cleaner import (
    clean_text,
    normalize_line_endings,
    normalize_whitespace,
    remove_control_characters,
)


def test_clean_text_removes_extra_spaces_and_normalizes_endings() -> None:
    raw = "Hello     world\t\tfrom   DocuMind.\r\nNext   line\rThird   line"
    cleaned = clean_text(raw)
    assert cleaned == "Hello world from DocuMind.\nNext line\nThird line"


def test_clean_text_collapses_multiple_blank_lines_preserving_paragraphs() -> None:
    raw = "Paragraph one.\n\n\n\n\nParagraph two.\n\n\nParagraph three."
    cleaned = clean_text(raw)
    assert cleaned == "Paragraph one.\n\nParagraph two.\n\nParagraph three."


def test_clean_text_removes_control_characters() -> None:
    raw = "Clean\x00\x07\x0b\x1f text\u200b with\ufeff valid\tspacing."
    cleaned = clean_text(raw)
    assert cleaned == "Clean text with valid spacing."


def test_clean_text_handles_empty_and_none() -> None:
    assert clean_text(None) == ""
    assert clean_text("") == ""
    assert clean_text("   \n\t\r\n  ") == ""


def test_clean_text_preserves_punctuation_numbers_dates_and_tables() -> None:
    raw = "Invoice #2026-12-11: Total = $1,250.75 (USD)! | Col1=A | Col2=99.5%"
    cleaned = clean_text(raw)
    assert cleaned == raw


def test_individual_cleaner_helpers() -> None:
    assert normalize_line_endings("a\r\nb\rc") == "a\nb\nc"
    assert remove_control_characters("a\x00b\x08c") == "abc"
    assert normalize_whitespace("  foo   bar  \n\n\n  baz  ") == "foo bar\n\nbaz"
