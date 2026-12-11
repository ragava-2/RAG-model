"""Multi-format document extraction module (PDF, DOCX, TXT, CSV, XLSX)."""

from __future__ import annotations

import csv
import io
import logging
from pathlib import Path
from typing import Iterable
from zipfile import BadZipFile

import docx
import fitz  # PyMuPDF
import pandas as pd
from docx.oxml.table import CT_Tbl
from docx.oxml.text.paragraph import CT_P
from docx.table import Table
from docx.text.paragraph import Paragraph
from openpyxl.utils.exceptions import InvalidFileException

from app.ingestion.ocr import OCRUnavailableError, ocr_pdf_page
from app.schemas import ExtractionResult

logger = logging.getLogger(__name__)

# Ordered encodings for text and CSV decoding.
# Note: latin-1 is intentionally omitted because it decodes arbitrary binary bytes without error.
_TEXT_ENCODINGS: tuple[str, ...] = ("utf-8", "cp1252")


def _decode_bytes(raw_bytes: bytes) -> str:
    """Decode raw bytes using BOM detection and safe fallback encodings."""
    if raw_bytes.startswith(b"\xef\xbb\xbf"):
        return raw_bytes.decode("utf-8-sig")
    if raw_bytes.startswith((b"\xff\xfe", b"\xfe\xff")):
        return raw_bytes.decode("utf-16")

    last_error: UnicodeDecodeError | None = None
    for encoding in _TEXT_ENCODINGS:
        try:
            return raw_bytes.decode(encoding)
        except UnicodeDecodeError as exc:
            last_error = exc

    raise UnicodeDecodeError(
        last_error.encoding if last_error else "utf-8",
        raw_bytes,
        last_error.start if last_error else 0,
        last_error.end if last_error else 1,
        "Unsupported or invalid character encoding.",
    )


def _format_dataframe(df: pd.DataFrame, header_prefix: str = "") -> str:
    """Convert a Pandas DataFrame into structured, readable text preserving column context."""
    # Drop completely empty rows and columns
    cleaned_df = df.replace(r"^\s*$", pd.NA, regex=True).dropna(how="all").dropna(axis=1, how="all")
    if cleaned_df.empty:
        return ""

    cleaned_df = cleaned_df.fillna("")
    columns = [str(col).strip() for col in cleaned_df.columns]

    lines: list[str] = []
    if header_prefix:
        lines.append(header_prefix)
    lines.append("Columns: " + " | ".join(columns))

    for row_num, (_, row) in enumerate(cleaned_df.iterrows(), start=1):
        cells = [f"{col}={str(val).strip()}" for col, val in zip(columns, row.tolist()) if str(val).strip()]
        if cells:
            lines.append(f"Row {row_num}: " + " | ".join(cells))

    return "\n".join(lines)


def _load_pdf(
    file_path: Path,
    document_id: str,
    document_name: str,
    ocr_enabled: bool = True,
    ocr_languages: str = "eng",
    ocr_dpi: int = 200,
    ocr_min_text_chars: int = 20,
    tesseract_cmd: str | None = None,
) -> list[ExtractionResult]:
    """Extract text page by page from a PDF file using PyMuPDF, with optional local OCR."""
    if file_path.stat().st_size == 0:
        return [
            ExtractionResult(
                document_id=document_id,
                document_name=document_name,
                file_type="pdf",
                extracted_text="",
                extraction_status="empty",
                error_message="PDF file is empty (0 bytes).",
            )
        ]

    doc: fitz.Document | None = None
    try:
        doc = fitz.open(str(file_path))
        if doc.needs_pass:
            return [
                ExtractionResult(
                    document_id=document_id,
                    document_name=document_name,
                    file_type="pdf",
                    extracted_text="",
                    extraction_status="failed",
                    error_message="PDF is password-protected and cannot be processed.",
                )
            ]

        if doc.page_count == 0:
            return [
                ExtractionResult(
                    document_id=document_id,
                    document_name=document_name,
                    file_type="pdf",
                    extracted_text="",
                    extraction_status="empty",
                    error_message="PDF contains no pages.",
                )
            ]

        results: list[ExtractionResult] = []
        has_images = False
        ocr_missing_message: str | None = None

        for page_index in range(doc.page_count):
            page = doc.load_page(page_index)
            page_text = (page.get_text("text") or "").strip()
            page_has_images = bool(page.get_images(full=False))
            if page_has_images:
                has_images = True

            # Skip OCR when native extractable text already meets threshold
            if len(page_text) >= ocr_min_text_chars and page_text:
                results.append(
                    ExtractionResult(
                        document_id=document_id,
                        document_name=document_name,
                        file_type="pdf",
                        extracted_text=page_text,
                        page_number=page_index + 1,
                        extraction_status="success",
                        ocr_applied=False,
                    )
                )
                continue

            # Attempt local OCR when enabled and page lacks sufficient text
            ocr_text = ""
            ocr_applied = False
            if ocr_enabled and (page_has_images or not page_text):
                try:
                    ocr_text = ocr_pdf_page(
                        page,
                        languages=ocr_languages,
                        dpi=ocr_dpi,
                        configured_cmd=tesseract_cmd,
                    )
                    if ocr_text:
                        ocr_applied = True
                except OCRUnavailableError as exc:
                    ocr_missing_message = str(exc)
                except Exception as exc:
                    logger.warning(
                        "OCR failed for '%s' page %d: %s",
                        document_name,
                        page_index + 1,
                        exc,
                    )

            combined_page_text = ocr_text if len(ocr_text) > len(page_text) else page_text
            if combined_page_text:
                results.append(
                    ExtractionResult(
                        document_id=document_id,
                        document_name=document_name,
                        file_type="pdf",
                        extracted_text=combined_page_text,
                        page_number=page_index + 1,
                        extraction_status="success",
                        ocr_applied=ocr_applied,
                    )
                )

        if results:
            return results

        if ocr_missing_message:
            return [
                ExtractionResult(
                    document_id=document_id,
                    document_name=document_name,
                    file_type="pdf",
                    extracted_text="",
                    page_number=1,
                    extraction_status="ocr_required",
                    error_message=ocr_missing_message,
                )
            ]

        if not ocr_enabled:
            return [
                ExtractionResult(
                    document_id=document_id,
                    document_name=document_name,
                    file_type="pdf",
                    extracted_text="",
                    page_number=1,
                    extraction_status="ocr_required",
                    error_message=(
                        "PDF has no extractable text and local OCR is disabled in configuration."
                    ),
                )
            ]

        # No extractable text was found across any page even after OCR check
        if has_images:
            return [
                ExtractionResult(
                    document_id=document_id,
                    document_name=document_name,
                    file_type="pdf",
                    extracted_text="",
                    page_number=1,
                    extraction_status="ocr_required",
                    error_message=(
                        "PDF appears to be scanned (contains images with no extractable text) "
                        "and OCR produced no readable text."
                    ),
                )
            ]

        return [
            ExtractionResult(
                document_id=document_id,
                document_name=document_name,
                file_type="pdf",
                extracted_text="",
                page_number=1,
                extraction_status="ocr_required",
                error_message="PDF contains no extractable text or readable scanned text for OCR.",
            )
        ]

    except (fitz.FileDataError, RuntimeError, ValueError, OSError) as exc:
        logger.warning("Failed to extract PDF '%s': %s", document_name, exc)
        return [
            ExtractionResult(
                document_id=document_id,
                document_name=document_name,
                file_type="pdf",
                extracted_text="",
                extraction_status="failed",
                error_message="Corrupted or unreadable PDF file.",
            )
        ]
    finally:
        if doc is not None:
            doc.close()


def _iter_docx_blocks(document: docx.Document) -> Iterable[Paragraph | Table]:
    """Yield Paragraph and Table objects in exact document body order."""
    body = document.element.body
    for child in body.iterchildren():
        if isinstance(child, CT_P):
            yield Paragraph(child, document)
        elif isinstance(child, CT_Tbl):
            yield Table(child, document)


def _load_docx(file_path: Path, document_id: str, document_name: str) -> list[ExtractionResult]:
    """Extract paragraphs and tables in reading order from a DOCX document."""
    try:
        document = docx.Document(str(file_path))
        blocks: list[str] = []

        for block in _iter_docx_blocks(document):
            if isinstance(block, Paragraph):
                text = block.text.strip()
                if text:
                    blocks.append(text)
            elif isinstance(block, Table):
                table_rows: list[str] = []
                for row in block.rows:
                    cell_values = [" ".join(cell.text.split()) for cell in row.cells]
                    if any(cell_values):
                        table_rows.append(" | ".join(cell_values))
                if table_rows:
                    blocks.append("\n".join(table_rows))

        combined = "\n\n".join(blocks).strip()
        if not combined:
            return [
                ExtractionResult(
                    document_id=document_id,
                    document_name=document_name,
                    file_type="docx",
                    extracted_text="",
                    extraction_status="empty",
                    error_message="DOCX document contains no extractable text.",
                )
            ]

        return [
            ExtractionResult(
                document_id=document_id,
                document_name=document_name,
                file_type="docx",
                extracted_text=combined,
                extraction_status="success",
            )
        ]

    except (BadZipFile, KeyError, ValueError, OSError, Exception) as exc:
        logger.warning("Failed to extract DOCX '%s': %s", document_name, exc)
        return [
            ExtractionResult(
                document_id=document_id,
                document_name=document_name,
                file_type="docx",
                extracted_text="",
                extraction_status="failed",
                error_message="Corrupted or invalid DOCX file.",
            )
        ]


def _load_txt(file_path: Path, document_id: str, document_name: str) -> list[ExtractionResult]:
    """Extract text from a plain text file with BOM and safe encoding fallback."""
    try:
        raw_bytes = file_path.read_bytes()
    except OSError as exc:
        logger.warning("Failed to read TXT '%s': %s", document_name, exc)
        return [
            ExtractionResult(
                document_id=document_id,
                document_name=document_name,
                file_type="txt",
                extracted_text="",
                extraction_status="failed",
                error_message="Failed to read text file.",
            )
        ]

    if not raw_bytes:
        return [
            ExtractionResult(
                document_id=document_id,
                document_name=document_name,
                file_type="txt",
                extracted_text="",
                extraction_status="empty",
                error_message="Text file is empty.",
            )
        ]

    try:
        decoded = _decode_bytes(raw_bytes)
    except UnicodeDecodeError:
        return [
            ExtractionResult(
                document_id=document_id,
                document_name=document_name,
                file_type="txt",
                extracted_text="",
                extraction_status="failed",
                error_message="Unable to decode text file: unsupported or invalid encoding.",
            )
        ]

    if not decoded.strip():
        return [
            ExtractionResult(
                document_id=document_id,
                document_name=document_name,
                file_type="txt",
                extracted_text="",
                extraction_status="empty",
                error_message="Text file contains no extractable text.",
            )
        ]

    return [
        ExtractionResult(
            document_id=document_id,
            document_name=document_name,
            file_type="txt",
            extracted_text=decoded,
            extraction_status="success",
        )
    ]


def _detect_csv_delimiter(sample_text: str) -> str:
    """Detect the likely delimiter for a CSV text sample, defaulting to comma."""
    try:
        dialect = csv.Sniffer().sniff(sample_text[:4096], delimiters=",;\t|")
        return dialect.delimiter
    except csv.Error:
        return ","


def _load_csv(file_path: Path, document_id: str, document_name: str) -> list[ExtractionResult]:
    """Extract tabular data from a CSV file using Pandas."""
    try:
        raw_bytes = file_path.read_bytes()
    except OSError:
        return [
            ExtractionResult(
                document_id=document_id,
                document_name=document_name,
                file_type="csv",
                extracted_text="",
                extraction_status="failed",
                error_message="Failed to read CSV file.",
            )
        ]

    if not raw_bytes or not raw_bytes.strip():
        return [
            ExtractionResult(
                document_id=document_id,
                document_name=document_name,
                file_type="csv",
                extracted_text="",
                extraction_status="empty",
                error_message="CSV file is empty.",
            )
        ]

    try:
        text = _decode_bytes(raw_bytes)
    except UnicodeDecodeError:
        return [
            ExtractionResult(
                document_id=document_id,
                document_name=document_name,
                file_type="csv",
                extracted_text="",
                extraction_status="failed",
                error_message="Unable to decode CSV file: invalid character encoding.",
            )
        ]

    delimiter = _detect_csv_delimiter(text)
    try:
        df = pd.read_csv(
            io.StringIO(text),
            sep=delimiter,
            dtype=str,
            keep_default_na=False,
            on_bad_lines="error",
        )
    except pd.errors.EmptyDataError:
        return [
            ExtractionResult(
                document_id=document_id,
                document_name=document_name,
                file_type="csv",
                extracted_text="",
                extraction_status="empty",
                error_message="CSV file contains no data.",
            )
        ]
    except (pd.errors.ParserError, csv.Error, ValueError) as exc:
        logger.warning("Malformed CSV '%s': %s", document_name, exc)
        return [
            ExtractionResult(
                document_id=document_id,
                document_name=document_name,
                file_type="csv",
                extracted_text="",
                extraction_status="failed",
                error_message="Malformed CSV file: inconsistent columns or invalid syntax.",
            )
        ]

    formatted = _format_dataframe(df)
    if not formatted:
        return [
            ExtractionResult(
                document_id=document_id,
                document_name=document_name,
                file_type="csv",
                extracted_text="",
                extraction_status="empty",
                error_message="CSV file contains no non-empty rows.",
            )
        ]

    return [
        ExtractionResult(
            document_id=document_id,
            document_name=document_name,
            file_type="csv",
            extracted_text=formatted,
            extraction_status="success",
        )
    ]


def _load_xlsx(file_path: Path, document_id: str, document_name: str) -> list[ExtractionResult]:
    """Extract every worksheet from an XLSX workbook using Pandas and OpenPyXL."""
    try:
        with pd.ExcelFile(file_path, engine="openpyxl") as excel_file:
            sheet_names = list(excel_file.sheet_names)
            if not sheet_names:
                return [
                    ExtractionResult(
                        document_id=document_id,
                        document_name=document_name,
                        file_type="xlsx",
                        extracted_text="",
                        extraction_status="empty",
                        error_message="Excel workbook contains no worksheets.",
                    )
                ]

            results: list[ExtractionResult] = []
            for sheet_name in sheet_names:
                df = pd.read_excel(
                    excel_file,
                    sheet_name=sheet_name,
                    dtype=str,
                    keep_default_na=False,
                )
                formatted = _format_dataframe(df, header_prefix=f"Worksheet: {sheet_name}")
                if not formatted:
                    results.append(
                        ExtractionResult(
                            document_id=document_id,
                            document_name=document_name,
                            file_type="xlsx",
                            extracted_text="",
                            sheet_name=sheet_name,
                            extraction_status="empty",
                            error_message=f"Worksheet '{sheet_name}' is empty.",
                        )
                    )
                else:
                    results.append(
                        ExtractionResult(
                            document_id=document_id,
                            document_name=document_name,
                            file_type="xlsx",
                            extracted_text=formatted,
                            sheet_name=sheet_name,
                            extraction_status="success",
                        )
                    )
            return results

    except (BadZipFile, InvalidFileException, ValueError, KeyError, OSError, Exception) as exc:
        logger.warning("Failed to extract XLSX '%s': %s", document_name, exc)
        return [
            ExtractionResult(
                document_id=document_id,
                document_name=document_name,
                file_type="xlsx",
                extracted_text="",
                extraction_status="failed",
                error_message="Corrupted or invalid XLSX workbook.",
            )
        ]


def load_document(
    file_path: Path,
    document_id: str,
    document_name: str | None = None,
    ocr_enabled: bool = True,
    ocr_languages: str = "eng",
    ocr_dpi: int = 200,
    ocr_min_text_chars: int = 20,
    tesseract_cmd: str | None = None,
) -> list[ExtractionResult]:
    """
    Extract text and structural metadata from a supported document.

    Supports PDF (with optional local Tesseract OCR), DOCX, TXT, CSV, and XLSX files
    and returns a list of consistent ExtractionResult entries.
    """
    resolved_path = Path(file_path)
    original_name = document_name or resolved_path.name
    extension = resolved_path.suffix.lower()
    file_type = extension.lstrip(".") or "unknown"

    if not resolved_path.exists() or not resolved_path.is_file():
        return [
            ExtractionResult(
                document_id=document_id,
                document_name=original_name,
                file_type=file_type,
                extracted_text="",
                extraction_status="failed",
                error_message="Document file could not be found for extraction.",
            )
        ]

    if extension == ".pdf":
        return _load_pdf(
            resolved_path,
            document_id,
            original_name,
            ocr_enabled=ocr_enabled,
            ocr_languages=ocr_languages,
            ocr_dpi=ocr_dpi,
            ocr_min_text_chars=ocr_min_text_chars,
            tesseract_cmd=tesseract_cmd,
        )

    loaders = {
        ".docx": _load_docx,
        ".txt": _load_txt,
        ".csv": _load_csv,
        ".xlsx": _load_xlsx,
    }

    loader = loaders.get(extension)
    if loader is None:
        return [
            ExtractionResult(
                document_id=document_id,
                document_name=original_name,
                file_type=file_type,
                extracted_text="",
                extraction_status="failed",
                error_message=f"Unsupported file format '{extension}'.",
            )
        ]

    return loader(resolved_path, document_id, original_name)
