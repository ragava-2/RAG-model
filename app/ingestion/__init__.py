"""Document ingestion package for loading, cleaning, chunking, and persistence."""

from app.ingestion.document_loader import load_document
from app.ingestion.pipeline import (
    DocumentNotFoundError,
    InvalidDocumentIdError,
    PayloadTooLargeError,
    UnsupportedFileError,
    delete_document,
    get_document_chunks,
    get_document_detail,
    list_document_records,
    list_documents,
    load_document_record,
    process_uploaded_files,
    save_document_record,
)
from app.ingestion.text_cleaner import (
    clean_text,
    normalize_line_endings,
    normalize_whitespace,
    remove_control_characters,
)
from app.ingestion.text_splitter import chunk_extraction_results, split_text, validate_chunk_config

__all__ = [
    "DocumentNotFoundError",
    "InvalidDocumentIdError",
    "PayloadTooLargeError",
    "UnsupportedFileError",
    "chunk_extraction_results",
    "clean_text",
    "delete_document",
    "get_document_chunks",
    "get_document_detail",
    "list_document_records",
    "list_documents",
    "load_document",
    "load_document_record",
    "normalize_line_endings",
    "normalize_whitespace",
    "process_uploaded_files",
    "remove_control_characters",
    "save_document_record",
    "split_text",
    "validate_chunk_config",
]
