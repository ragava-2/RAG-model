"""Text normalization and cleaning utilities for extracted document content."""

from __future__ import annotations

import re
from typing import Optional

# Control characters excluding tab (\x09) and newline (\x0a)
_CONTROL_CHARS_RE = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f\u200b-\u200d\ufeff]")
# Horizontal whitespace runs (spaces, tabs, non-breaking spaces)
_HORIZONTAL_WS_RE = re.compile(r"[ \t\u00a0]+")
# Excessive blank lines (3 or more consecutive newlines)
_MULTI_NEWLINE_RE = re.compile(r"\n{3,}")


def normalize_line_endings(text: str) -> str:
    """Convert Windows (CRLF) and legacy Mac (CR) line endings to LF."""
    return text.replace("\r\n", "\n").replace("\r", "\n")


def remove_control_characters(text: str) -> str:
    """Strip unwanted control and zero-width characters while keeping newlines and tabs."""
    return _CONTROL_CHARS_RE.sub("", text)


def normalize_whitespace(text: str) -> str:
    """Collapse redundant inline spaces and excessive blank lines while keeping paragraphs."""
    lines = text.split("\n")
    cleaned_lines = [_HORIZONTAL_WS_RE.sub(" ", line).strip() for line in lines]
    joined = "\n".join(cleaned_lines)
    collapsed = _MULTI_NEWLINE_RE.sub("\n\n", joined)
    return collapsed.strip()


def clean_text(text: Optional[str]) -> str:
    """
    Clean extracted text safely for downstream chunking and retrieval.

    Preserves punctuation, numbers, dates, technical identifiers, paragraph breaks,
    and structured table delimiters while removing control characters and noise.
    """
    if text is None or not isinstance(text, str):
        return ""
    if not text.strip():
        return ""

    normalized = normalize_line_endings(text)
    without_controls = remove_control_characters(normalized)
    return normalize_whitespace(without_controls)
