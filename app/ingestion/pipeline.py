"""Reusable multi-document upload validation, processing pipeline, and persistence."""

from __future__ import annotations

import hashlib
import io
import json
import logging
import re
import uuid
import zipfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional, Sequence

from fastapi import UploadFile

from app.config import Settings
from app.ingestion.document_loader import load_document
from app.ingestion.text_cleaner import clean_text
from app.ingestion.text_splitter import chunk_extraction_results
from app.schemas import (
    DeleteDocumentResponse,
    DocumentChunksResponse,
    DocumentDetail,
    DocumentListResponse,
    DocumentSummary,
    ExtractionResult,
    FileUploadResult,
    StoredDocumentRecord,
    UploadResponse,
)

logger = logging.getLogger(__name__)

_DOC_ID_RE = re.compile(r"^[a-f0-9]{32}$")
_READ_CHUNK_BYTES = 64 * 1024  # 64 KB streaming chunks
_PREVIEW_CHAR_LIMIT = 1500


class DocumentNotFoundError(Exception):
    """Raised when a requested document ID does not exist."""


class InvalidDocumentIdError(Exception):
    """Raised when a supplied document ID is malformed or unsafe."""


class PayloadTooLargeError(Exception):
    """Raised when an uploaded file exceeds the configured maximum size."""


class UnsupportedFileError(Exception):
    """Raised when an uploaded file fails extension or content validation."""


def sanitize_filename(raw_filename: Optional[str]) -> str:
    """
    Extract a safe display filename and strip any directory traversal components.
    """
    if not raw_filename:
        return ""
    # Handle both POSIX and Windows separators regardless of client OS
    basename = raw_filename.replace("\\", "/").split("/")[-1]
    # Remove null bytes and control characters
    cleaned = re.sub(r"[\x00-\x1f\x7f]", "", basename).strip()
    if cleaned in {"", ".", ".."}:
        return ""
    return cleaned


def validate_document_id(document_id: str) -> str:
    """Validate document_id format to prevent path traversal."""
    if not document_id or not _DOC_ID_RE.match(document_id):
        raise InvalidDocumentIdError("Invalid document ID format.")
    return document_id


def _validate_file_content(raw_bytes: bytes, extension: str) -> None:
    """
    Verify actual file content signatures match the declared extension where practical.
    """
    if extension == ".pdf":
        if b"%PDF-" not in raw_bytes[:1024]:
            raise UnsupportedFileError("File content does not match a valid PDF header.")
        return

    if extension in {".docx", ".xlsx"}:
        if not raw_bytes.startswith((b"PK\x03\x04", b"PK\x05\x06")):
            raise UnsupportedFileError(
                f"File content is not a valid {extension.upper().lstrip('.')} archive."
            )
        try:
            with zipfile.ZipFile(io.BytesIO(raw_bytes)) as zf:
                names = set(zf.namelist())
        except zipfile.BadZipFile as exc:
            raise UnsupportedFileError(
                f"Corrupted {extension.upper().lstrip('.')} archive structure."
            ) from exc

        required_entry = "word/document.xml" if extension == ".docx" else "xl/workbook.xml"
        if required_entry not in names:
            raise UnsupportedFileError(
                f"File does not appear to be a valid {extension.upper().lstrip('.')} document."
            )
        return

    if extension in {".txt", ".csv"}:
        is_utf16 = raw_bytes.startswith((b"\xff\xfe", b"\xfe\xff"))
        if not is_utf16 and b"\x00" in raw_bytes[:8192]:
            raise UnsupportedFileError(
                f"Binary content is not allowed for {extension.upper().lstrip('.')} files."
            )


async def _read_and_validate_upload(
    upload_file: UploadFile,
    settings: Settings,
) -> tuple[str, str, bytes]:
    """
    Validate filename, extension, size (streaming before disk write), and content signature.

    Returns (safe_display_name, normalized_extension, raw_bytes).
    """
    safe_name = sanitize_filename(upload_file.filename)
    if not safe_name:
        raise UnsupportedFileError("Missing or invalid filename.")

    extension = Path(safe_name).suffix.lower()
    if extension not in settings.allowed_extensions:
        allowed_str = ", ".join(settings.allowed_extensions)
        raise UnsupportedFileError(
            f"Unsupported file format '{extension or 'none'}'. Allowed formats: {allowed_str}."
        )

    max_bytes = settings.max_upload_size_bytes
    buffer = bytearray()

    while True:
        chunk = await upload_file.read(_READ_CHUNK_BYTES)
        if not chunk:
            break
        buffer.extend(chunk)
        if len(buffer) > max_bytes:
            raise PayloadTooLargeError(
                f"File '{safe_name}' exceeds the maximum allowed size of {settings.max_upload_size_mb} MB."
            )

    if len(buffer) == 0:
        raise UnsupportedFileError(f"File '{safe_name}' is empty (0 bytes).")

    raw_bytes = bytes(buffer)
    _validate_file_content(raw_bytes, extension)
    return safe_name, extension, raw_bytes


def _save_original_file(
    raw_bytes: bytes,
    document_id: str,
    extension: str,
    settings: Settings,
) -> tuple[str, Path]:
    """Save validated upload bytes under a collision-free unique filename."""
    settings.ensure_directories()
    stored_filename = f"{document_id}{extension}"
    target_path = (settings.upload_dir / stored_filename).resolve()

    if target_path.parent != settings.upload_dir.resolve():
        raise RuntimeError("Resolved upload path escapes configured upload directory.")

    target_path.write_bytes(raw_bytes)
    return stored_filename, target_path


def _record_path(document_id: str, settings: Settings) -> Path:
    """Return the validated JSON record path for a document ID."""
    validate_document_id(document_id)
    path = (settings.documents_data_dir / f"{document_id}.json").resolve()
    if path.parent != settings.documents_data_dir.resolve():
        raise InvalidDocumentIdError("Resolved metadata path escapes configured data directory.")
    return path


def save_document_record(record: StoredDocumentRecord, settings: Settings) -> None:
    """Persist a StoredDocumentRecord safely to disk."""
    settings.ensure_directories()
    target = _record_path(record.document_id, settings)
    target.write_text(record.model_dump_json(indent=2), encoding="utf-8")


def _save_record(record: StoredDocumentRecord, settings: Settings) -> None:
    """Backward-compatible internal alias for save_document_record."""
    save_document_record(record, settings)


def load_document_record(
    document_id: str,
    settings: Settings,
    owner_id: Optional[str] = None,
) -> StoredDocumentRecord:
    """Load a persisted StoredDocumentRecord and enforce optional owner_id isolation."""
    target = _record_path(document_id, settings)
    if not target.exists():
        raise DocumentNotFoundError(f"Document '{document_id}' was not found.")
    try:
        payload = json.loads(target.read_text(encoding="utf-8"))
        record = StoredDocumentRecord.model_validate(payload)
    except Exception as exc:
        logger.error("Corrupted metadata record for document '%s': %s", document_id, exc)
        raise DocumentNotFoundError(f"Document '{document_id}' metadata is unavailable.") from exc

    if owner_id is not None and record.owner_id != owner_id:
        raise DocumentNotFoundError(f"Document '{document_id}' was not found.")
    return record


def _load_record(
    document_id: str,
    settings: Settings,
    owner_id: Optional[str] = None,
) -> StoredDocumentRecord:
    """Backward-compatible internal alias for load_document_record."""
    return load_document_record(document_id, settings, owner_id=owner_id)


def list_document_records(
    settings: Settings,
    owner_id: Optional[str] = None,
) -> list[StoredDocumentRecord]:
    """Load persisted StoredDocumentRecord entries (filtered by owner_id when supplied), sorted newest first."""
    settings.ensure_directories()
    records: list[StoredDocumentRecord] = []

    for json_file in settings.documents_data_dir.glob("*.json"):
        try:
            payload = json.loads(json_file.read_text(encoding="utf-8"))
            record = StoredDocumentRecord.model_validate(payload)
            if owner_id is not None and record.owner_id != owner_id:
                continue
            records.append(record)
        except Exception as exc:
            logger.warning("Skipping unreadable document record '%s': %s", json_file.name, exc)

    records.sort(key=lambda doc: doc.uploaded_at, reverse=True)
    return records


def _find_duplicate_by_hash(
    file_hash: str,
    owner_id: str,
    settings: Settings,
) -> Optional[StoredDocumentRecord]:
    """Find an existing processed/ocr_required document with matching SHA-256 hash for the same owner."""
    for record in list_document_records(settings, owner_id=owner_id):
        if record.file_hash and record.file_hash == file_hash:
            return record
    return None


def _assess_extraction_quality(cleaned_char_count: int, doc_status: str, ocr_applied: bool) -> str:
    """Classify extraction completeness based on status and extracted character volume."""
    if doc_status in {"empty", "failed", "ocr_required"} or cleaned_char_count == 0:
        return "none"
    if ocr_applied and cleaned_char_count < 120:
        return "low"
    if cleaned_char_count < 80:
        return "medium"
    return "high"


def process_single_file_bytes(
    raw_bytes: bytes,
    safe_name: str,
    extension: str,
    settings: Settings,
    owner_id: str = "default",
    replace_existing: bool = False,
) -> FileUploadResult:
    """
    Persist, extract, clean, chunk, and store metadata for a single validated document.

    Computes SHA-256 hash for duplicate detection and enforces owner_id isolation.
    """
    file_type = extension.lstrip(".")
    file_size_bytes = len(raw_bytes)
    file_hash = hashlib.sha256(raw_bytes).hexdigest()

    existing_dup = _find_duplicate_by_hash(file_hash, owner_id=owner_id, settings=settings)
    if existing_dup is not None and not replace_existing:
        logger.info(
            "Duplicate upload detected for '%s' (hash=%s, existing_document_id=%s)",
            safe_name,
            file_hash[:12],
            existing_dup.document_id,
        )
        return FileUploadResult(
            document_name=safe_name,
            document_id=existing_dup.document_id,
            file_type=file_type,
            file_size_bytes=file_size_bytes,
            status="duplicate",
            extraction_status=existing_dup.extraction_status,
            error_message=(
                f"Duplicate file content matches existing document '{existing_dup.document_name}' "
                f"(ID: {existing_dup.document_id}). Skipped redundant storage and indexing."
            ),
            extracted_char_count=existing_dup.cleaned_char_count,
            chunk_count=existing_dup.chunk_count,
            file_hash=file_hash,
            duplicate_of_document_id=existing_dup.document_id,
            ocr_applied=existing_dup.ocr_applied,
            extraction_quality=existing_dup.extraction_quality,
        )

    document_id = existing_dup.document_id if (existing_dup is not None and replace_existing) else uuid.uuid4().hex
    stored_filename, upload_path = _save_original_file(raw_bytes, document_id, extension, settings)
    logger.info(
        "Saved upload '%s' (%d bytes, owner=%s) as document_id=%s",
        safe_name,
        file_size_bytes,
        owner_id,
        document_id,
    )

    try:
        raw_segments = load_document(
            upload_path,
            document_id=document_id,
            document_name=safe_name,
            ocr_enabled=settings.ocr_enabled,
            ocr_languages=settings.ocr_languages,
            ocr_dpi=settings.ocr_dpi,
            ocr_min_text_chars=settings.ocr_min_text_chars,
            tesseract_cmd=settings.tesseract_cmd,
        )

        raw_char_count = sum(len(seg.extracted_text) for seg in raw_segments)
        cleaned_segments: list[ExtractionResult] = []
        for seg in raw_segments:
            cleaned_text = clean_text(seg.extracted_text) if seg.extraction_status == "success" else ""
            status = seg.extraction_status
            error_msg = seg.error_message
            if status == "success" and not cleaned_text:
                status = "empty"
                error_msg = "Document segment produced no text after cleaning."

            cleaned_segments.append(
                ExtractionResult(
                    document_id=seg.document_id,
                    document_name=seg.document_name,
                    file_type=seg.file_type,
                    extracted_text=cleaned_text,
                    page_number=seg.page_number,
                    sheet_name=seg.sheet_name,
                    extraction_status=status,
                    error_message=error_msg,
                    ocr_applied=seg.ocr_applied,
                )
            )

        successful_segments = [s for s in cleaned_segments if s.extraction_status == "success"]
        ocr_segments = [s for s in cleaned_segments if s.extraction_status == "ocr_required"]
        failed_segments = [s for s in cleaned_segments if s.extraction_status == "failed"]

        if successful_segments:
            doc_status = "processed"
            overall_extraction_status = "success"
            error_message = None
            chunks = chunk_extraction_results(
                successful_segments,
                chunk_size=settings.chunk_size,
                chunk_overlap=settings.chunk_overlap,
            )
            combined_cleaned_text = "\n\n".join(s.extracted_text for s in successful_segments)
        elif ocr_segments:
            doc_status = "ocr_required"
            overall_extraction_status = "ocr_required"
            error_message = ocr_segments[0].error_message
            chunks = []
            combined_cleaned_text = ""
        elif failed_segments:
            # Clean up failed uploaded binary only when not replacing a valid prior doc
            if existing_dup is None:
                upload_path.unlink(missing_ok=True)
            return FileUploadResult(
                document_name=safe_name,
                document_id=None,
                file_type=file_type,
                file_size_bytes=file_size_bytes,
                status="failed",
                extraction_status="failed",
                error_message=failed_segments[0].error_message or "Document extraction failed.",
                file_hash=file_hash,
                extraction_quality="none",
            )
        else:
            if existing_dup is None:
                upload_path.unlink(missing_ok=True)
            empty_msg = (
                cleaned_segments[0].error_message
                if cleaned_segments and cleaned_segments[0].error_message
                else "Document contains no extractable text."
            )
            return FileUploadResult(
                document_name=safe_name,
                document_id=None,
                file_type=file_type,
                file_size_bytes=file_size_bytes,
                status="empty",
                extraction_status="empty",
                error_message=empty_msg,
                file_hash=file_hash,
                extraction_quality="none",
            )

        page_numbers = [s.page_number for s in cleaned_segments if s.page_number is not None]
        sheet_names = [s.sheet_name for s in cleaned_segments if s.sheet_name is not None]
        ocr_pages = [s.page_number for s in successful_segments if s.ocr_applied and s.page_number is not None]
        ocr_applied = bool(ocr_pages) or any(s.ocr_applied for s in successful_segments)
        extraction_quality = _assess_extraction_quality(len(combined_cleaned_text), doc_status, ocr_applied)

        preview = combined_cleaned_text[:_PREVIEW_CHAR_LIMIT]
        if len(combined_cleaned_text) > _PREVIEW_CHAR_LIMIT:
            preview += "..."

        record = StoredDocumentRecord(
            document_id=document_id,
            document_name=safe_name,
            file_type=file_type,
            file_size_bytes=file_size_bytes,
            uploaded_at=datetime.now(timezone.utc),
            status=doc_status,
            extraction_status=overall_extraction_status,
            error_message=error_message,
            page_count=max(page_numbers) if page_numbers else None,
            sheet_names=sheet_names,
            extracted_char_count=raw_char_count,
            cleaned_char_count=len(combined_cleaned_text),
            chunk_count=len(chunks),
            extracted_text_preview=preview,
            extracted_text=combined_cleaned_text,
            segments=cleaned_segments,
            stored_filename=stored_filename,
            chunks=chunks,
            owner_id=owner_id,
            file_hash=file_hash,
            extraction_quality=extraction_quality,
            ocr_applied=ocr_applied,
            ocr_pages=ocr_pages,
        )
        _save_record(record, settings)

        logger.info(
            "Processed document_id=%s (%s): status=%s, chars=%d, chunks=%d, ocr=%s, quality=%s",
            document_id,
            safe_name,
            doc_status,
            len(combined_cleaned_text),
            len(chunks),
            ocr_applied,
            extraction_quality,
        )

        return FileUploadResult(
            document_name=safe_name,
            document_id=document_id,
            file_type=file_type,
            file_size_bytes=file_size_bytes,
            status=doc_status,
            extraction_status=overall_extraction_status,
            error_message=error_message,
            extracted_char_count=len(combined_cleaned_text),
            chunk_count=len(chunks),
            file_hash=file_hash,
            ocr_applied=ocr_applied,
            extraction_quality=extraction_quality,
        )

    except Exception as exc:
        logger.exception("Unexpected error processing '%s': %s", safe_name, exc)
        if existing_dup is None:
            upload_path.unlink(missing_ok=True)
        return FileUploadResult(
            document_name=safe_name,
            document_id=None,
            file_type=file_type,
            file_size_bytes=file_size_bytes,
            status="failed",
            extraction_status="failed",
            error_message="An unexpected error occurred while processing the document.",
            file_hash=file_hash,
            extraction_quality="none",
        )


async def process_uploaded_files(
    files: Sequence[UploadFile],
    settings: Settings,
    owner_id: str = "default",
    replace_existing: bool = False,
) -> tuple[UploadResponse, int]:
    """
    Process one or multiple uploaded documents independently for a specific owner.

    Returns (UploadResponse, suggested_http_status_code).
    """
    results: list[FileUploadResult] = []
    saw_payload_too_large = False

    for upload_file in files:
        raw_display_name = sanitize_filename(upload_file.filename) or "unnamed_file"
        try:
            safe_name, extension, raw_bytes = await _read_and_validate_upload(upload_file, settings)
            result = process_single_file_bytes(
                raw_bytes,
                safe_name,
                extension,
                settings,
                owner_id=owner_id,
                replace_existing=replace_existing,
            )
            results.append(result)
        except PayloadTooLargeError as exc:
            saw_payload_too_large = True
            logger.warning("Upload rejected (size limit): %s", exc)
            results.append(
                FileUploadResult(
                    document_name=raw_display_name,
                    file_type=Path(raw_display_name).suffix.lower().lstrip(".") or None,
                    status="failed",
                    extraction_status="failed",
                    error_message=str(exc),
                )
            )
        except UnsupportedFileError as exc:
            logger.warning("Upload rejected (validation): %s", exc)
            results.append(
                FileUploadResult(
                    document_name=raw_display_name,
                    file_type=Path(raw_display_name).suffix.lower().lstrip(".") or None,
                    status="failed",
                    extraction_status="failed",
                    error_message=str(exc),
                )
            )
        except Exception as exc:
            logger.exception("Upload failed unexpectedly for '%s': %s", raw_display_name, exc)
            results.append(
                FileUploadResult(
                    document_name=raw_display_name,
                    status="failed",
                    extraction_status="failed",
                    error_message="Failed to process uploaded file.",
                )
            )
        finally:
            await upload_file.close()

    succeeded_count = sum(1 for r in results if r.status in {"processed", "ocr_required", "duplicate"})
    failed_count = len(results) - succeeded_count

    if succeeded_count == 0:
        status_code = 413 if saw_payload_too_large and len(results) == 1 else 400
        message = results[0].error_message if len(results) == 1 and results[0].error_message else "All uploaded files failed validation or processing."
    elif failed_count > 0:
        status_code = 200
        message = f"Processed {succeeded_count} file(s) with {failed_count} failure(s)."
    else:
        dup_count = sum(1 for r in results if r.status == "duplicate")
        status_code = 201 if dup_count < succeeded_count else 200
        message = (
            f"Successfully processed {succeeded_count - dup_count} document(s)"
            + (f" ({dup_count} duplicate skipped)." if dup_count else ".")
        )

    response = UploadResponse(
        message=message,
        total_files=len(results),
        succeeded_count=succeeded_count,
        failed_count=failed_count,
        results=results,
    )
    return response, status_code


def list_documents(settings: Settings, owner_id: Optional[str] = None) -> DocumentListResponse:
    """List persisted documents for an owner (or all if owner_id is None) sorted newest first."""
    records = list_document_records(settings, owner_id=owner_id)
    summaries = [DocumentSummary.model_validate(record.model_dump()) for record in records]
    return DocumentListResponse(total_documents=len(summaries), documents=summaries)


def get_document_detail(
    document_id: str,
    settings: Settings,
    owner_id: Optional[str] = None,
) -> DocumentDetail:
    """Retrieve document details and processing summary by document ID."""
    record = _load_record(document_id, settings, owner_id=owner_id)
    return DocumentDetail.model_validate(record.model_dump())


def get_document_chunks(
    document_id: str,
    settings: Settings,
    owner_id: Optional[str] = None,
) -> DocumentChunksResponse:
    """Retrieve all extracted and split chunks for a given document ID."""
    record = _load_record(document_id, settings, owner_id=owner_id)
    return DocumentChunksResponse(
        document_id=record.document_id,
        document_name=record.document_name,
        file_type=record.file_type,
        total_chunks=len(record.chunks),
        chunks=record.chunks,
    )


def delete_document(
    document_id: str,
    settings: Settings,
    owner_id: Optional[str] = None,
) -> DeleteDocumentResponse:
    """Delete a document's stored original file and its processed metadata/chunks."""
    record = _load_record(document_id, settings, owner_id=owner_id)
    record_file = _record_path(document_id, settings)

    # Delete original stored file safely
    safe_stored_name = Path(record.stored_filename).name
    upload_path = (settings.upload_dir / safe_stored_name).resolve()
    if upload_path.parent == settings.upload_dir.resolve():
        upload_path.unlink(missing_ok=True)

    record_file.unlink(missing_ok=True)
    logger.info("Deleted document_id=%s (%s, owner=%s)", document_id, record.document_name, record.owner_id)

    return DeleteDocumentResponse(
        message="Document and associated processing data deleted successfully.",
        document_id=record.document_id,
        document_name=record.document_name,
    )
