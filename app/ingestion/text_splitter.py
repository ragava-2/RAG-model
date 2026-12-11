"""Paragraph-aware text chunking with configurable size, overlap, and metadata."""

from __future__ import annotations

import re
from typing import Sequence

from app.schemas import ExtractionResult, TextChunk

_SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?])\s+")


def validate_chunk_config(chunk_size: int, chunk_overlap: int) -> None:
    """Validate chunk size and overlap parameters."""
    if chunk_size <= 0:
        raise ValueError(f"chunk_size must be positive, got {chunk_size}.")
    if chunk_overlap < 0:
        raise ValueError(f"chunk_overlap must be non-negative, got {chunk_overlap}.")
    if chunk_overlap >= chunk_size:
        raise ValueError(
            f"chunk_overlap ({chunk_overlap}) must be strictly smaller than chunk_size ({chunk_size})."
        )


def _split_long_unit(text: str, max_len: int) -> list[str]:
    """
    Split a single oversized paragraph into pieces <= max_len without losing characters.

    Prefers line breaks, then sentence boundaries, then word boundaries, and falls
    back to exact character slicing only when a single token exceeds max_len.
    """
    if len(text) <= max_len:
        return [text]

    # First try splitting by single newline if present
    if "\n" in text:
        lines = [line.strip() for line in text.split("\n") if line.strip()]
        if len(lines) > 1:
            return _pack_pieces(lines, max_len, joiner="\n")

    # Next try splitting by sentence boundaries
    sentences = [s.strip() for s in _SENTENCE_SPLIT_RE.split(text) if s.strip()]
    if len(sentences) > 1:
        return _pack_pieces(sentences, max_len, joiner=" ")

    # Next split by whitespace (word boundaries)
    words = text.split()
    if len(words) > 1:
        return _pack_pieces(words, max_len, joiner=" ")

    # Unbroken token longer than max_len: slice directly so nothing is ever lost
    return [text[i : i + max_len] for i in range(0, len(text), max_len)]


def _pack_pieces(pieces: list[str], max_len: int, joiner: str) -> list[str]:
    """Greedily pack sub-pieces into segments no longer than max_len."""
    packed: list[str] = []
    current = ""

    for piece in pieces:
        if len(piece) > max_len:
            if current:
                packed.append(current)
                current = ""
            # Recurse to split an oversized sentence/word further
            if joiner == "\n":
                packed.extend(_split_long_unit(piece, max_len))
            elif joiner == " " and " " not in piece:
                packed.extend(piece[i : i + max_len] for i in range(0, len(piece), max_len))
            else:
                words = piece.split()
                if len(words) > 1:
                    packed.extend(_pack_pieces(words, max_len, joiner=" "))
                else:
                    packed.extend(piece[i : i + max_len] for i in range(0, len(piece), max_len))
            continue

        candidate = f"{current}{joiner}{piece}" if current else piece
        if len(candidate) <= max_len:
            current = candidate
        else:
            if current:
                packed.append(current)
            current = piece

    if current:
        packed.append(current)
    return packed


def _extract_overlap_tail(text: str, max_overlap: int) -> str:
    """
    Extract up to max_overlap trailing characters aligned to a word boundary when possible.
    """
    if max_overlap <= 0 or not text:
        return ""
    if len(text) <= max_overlap:
        return text

    tail = text[-max_overlap:]
    # Prefer starting cleanly after whitespace so words aren't severed mid-word
    first_space = tail.find(" ")
    if 0 <= first_space < len(tail) - 1:
        aligned = tail[first_space + 1 :].lstrip()
        if aligned:
            return aligned
    return tail


def split_text(text: str, chunk_size: int = 1000, chunk_overlap: int = 150) -> list[str]:
    """
    Split text into paragraph-aware chunks with configurable overlap.

    Guarantees that all non-whitespace content from the input appears across the
    returned chunks and no chunk exceeds chunk_size.
    """
    validate_chunk_config(chunk_size, chunk_overlap)

    cleaned = text.strip() if text else ""
    if not cleaned:
        return []
    if len(cleaned) <= chunk_size:
        return [cleaned]

    # Break into paragraphs and keep a joiner tag so paragraph breaks stay intact
    raw_paragraphs = [p.strip() for p in re.split(r"\n{2,}", cleaned) if p.strip()]
    units: list[tuple[str, str]] = []
    for idx, para in enumerate(raw_paragraphs):
        sub_pieces = _split_long_unit(para, chunk_size)
        for sub_idx, piece in enumerate(sub_pieces):
            sep = "\n\n" if (idx > 0 and sub_idx == 0) else " "
            units.append((piece, sep))

    chunks: list[str] = []
    i = 0
    overlap_prefix = ""

    while i < len(units):
        piece_text, piece_sep = units[i]

        if overlap_prefix:
            # Ensure adding overlap never forces us to exceed chunk_size or drop the next unit
            join_sep = "\n\n" if piece_sep == "\n\n" else " "
            available = chunk_size - len(join_sep) - len(piece_text)
            if available >= 10:
                trimmed_overlap = _extract_overlap_tail(overlap_prefix, min(chunk_overlap, available))
                current_chunk = f"{trimmed_overlap}{join_sep}{piece_text}" if trimmed_overlap else piece_text
            else:
                current_chunk = piece_text
        else:
            current_chunk = piece_text

        j = i + 1
        while j < len(units):
            next_text, next_sep = units[j]
            candidate = f"{current_chunk}{next_sep}{next_text}"
            if len(candidate) <= chunk_size:
                current_chunk = candidate
                j += 1
            else:
                break

        chunks.append(current_chunk)
        if j >= len(units):
            break

        overlap_prefix = _extract_overlap_tail(current_chunk, chunk_overlap)
        i = j

    return chunks


def chunk_extraction_results(
    results: Sequence[ExtractionResult],
    chunk_size: int = 1000,
    chunk_overlap: int = 150,
) -> list[TextChunk]:
    """
    Convert a sequence of cleaned ExtractionResult objects into indexed TextChunk objects.

    Preserves document_id, document_name, file_type, page_number, and sheet_name metadata.
    """
    validate_chunk_config(chunk_size, chunk_overlap)

    all_chunks: list[TextChunk] = []
    chunk_index = 0

    for result in results:
        if result.extraction_status != "success" or not result.extracted_text.strip():
            continue

        split_pieces = split_text(
            result.extracted_text,
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
        )
        for piece in split_pieces:
            all_chunks.append(
                TextChunk(
                    chunk_id=f"{result.document_id}_chunk_{chunk_index}",
                    document_id=result.document_id,
                    document_name=result.document_name,
                    file_type=result.file_type,
                    chunk_index=chunk_index,
                    chunk_text=piece,
                    page_number=result.page_number,
                    sheet_name=result.sheet_name,
                )
            )
            chunk_index += 1

    return all_chunks
