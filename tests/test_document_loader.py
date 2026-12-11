"""Automated tests for multi-format document extraction (PDF, DOCX, TXT, CSV, XLSX)."""

from __future__ import annotations

from pathlib import Path

import docx
import fitz  # PyMuPDF
import openpyxl

from app.ingestion.document_loader import load_document


# ---------------------------------------------------------------------------
# A. PDF Extraction Tests
# ---------------------------------------------------------------------------
def test_pdf_valid_single_page(tmp_path: Path) -> None:
    pdf_path = tmp_path / "sample.pdf"
    doc = fitz.open()
    page = doc.new_page()
    page.insert_text((72, 72), "DocuMind AI Phase 1 PDF extraction test.")
    doc.save(str(pdf_path))
    doc.close()

    results = load_document(pdf_path, document_id="doc1", document_name="sample.pdf")
    assert len(results) == 1
    assert results[0].extraction_status == "success"
    assert results[0].file_type == "pdf"
    assert results[0].page_number == 1
    assert "DocuMind AI Phase 1 PDF extraction test." in results[0].extracted_text


def test_pdf_multipage_preserves_page_numbers(tmp_path: Path) -> None:
    pdf_path = tmp_path / "multipage.pdf"
    doc = fitz.open()
    for idx in range(1, 4):
        page = doc.new_page()
        page.insert_text((72, 72), f"Content on page number {idx}.")
    doc.save(str(pdf_path))
    doc.close()

    results = load_document(pdf_path, document_id="doc2", document_name="multipage.pdf")
    assert len(results) == 3
    assert [r.page_number for r in results] == [1, 2, 3]
    for idx, res in enumerate(results, start=1):
        assert res.extraction_status == "success"
        assert f"Content on page number {idx}." in res.extracted_text


def test_pdf_empty_file(tmp_path: Path) -> None:
    pdf_path = tmp_path / "empty.pdf"
    pdf_path.write_bytes(b"")

    results = load_document(pdf_path, document_id="doc3", document_name="empty.pdf")
    assert len(results) == 1
    assert results[0].extraction_status == "empty"
    assert results[0].error_message is not None


def test_pdf_corrupted(tmp_path: Path) -> None:
    pdf_path = tmp_path / "corrupted.pdf"
    pdf_path.write_bytes(b"%PDF-1.4\nnot-a-valid-pdf-body-corrupted-bytes")

    results = load_document(pdf_path, document_id="doc4", document_name="corrupted.pdf")
    assert len(results) == 1
    assert results[0].extraction_status == "failed"
    assert results[0].error_message is not None


def test_pdf_no_extractable_text_reports_ocr_required(tmp_path: Path) -> None:
    pdf_path = tmp_path / "scanned.pdf"
    doc = fitz.open()
    page = doc.new_page()
    # Create an image-only pixmap page with no embedded text layer
    pix = fitz.Pixmap(fitz.csRGB, fitz.IRect(0, 0, 50, 50), 0)
    pix.clear_with(255)
    page.insert_image(fitz.Rect(20, 20, 120, 120), pixmap=pix)
    doc.save(str(pdf_path))
    doc.close()

    results = load_document(pdf_path, document_id="doc5", document_name="scanned.pdf")
    assert len(results) == 1
    assert results[0].extraction_status == "ocr_required"
    assert results[0].extracted_text == ""
    assert "OCR" in (results[0].error_message or "")


def test_pdf_password_protected(tmp_path: Path) -> None:
    pdf_path = tmp_path / "protected.pdf"
    doc = fitz.open()
    page = doc.new_page()
    page.insert_text((72, 72), "Confidential content")
    doc.save(
        str(pdf_path),
        encryption=fitz.PDF_ENCRYPT_AES_256,
        owner_pw="owner-secret",
        user_pw="user-secret",
    )
    doc.close()

    results = load_document(pdf_path, document_id="doc6", document_name="protected.pdf")
    assert len(results) == 1
    assert results[0].extraction_status == "failed"
    assert "password" in (results[0].error_message or "").lower()


# ---------------------------------------------------------------------------
# B. DOCX Extraction Tests
# ---------------------------------------------------------------------------
def test_docx_paragraphs_and_tables(tmp_path: Path) -> None:
    docx_path = tmp_path / "report.docx"
    document = docx.Document()
    document.add_paragraph("Executive Summary: DocuMind AI architecture.")

    table = document.add_table(rows=2, cols=2)
    table.cell(0, 0).text = "Module"
    table.cell(0, 1).text = "Status"
    table.cell(1, 0).text = "Ingestion"
    table.cell(1, 1).text = "Complete"

    document.add_paragraph("Conclusion paragraph.")
    document.save(str(docx_path))

    results = load_document(docx_path, document_id="doc7", document_name="report.docx")
    assert len(results) == 1
    res = results[0]
    assert res.extraction_status == "success"
    assert res.file_type == "docx"
    assert "Executive Summary: DocuMind AI architecture." in res.extracted_text
    assert "Module | Status" in res.extracted_text
    assert "Ingestion | Complete" in res.extracted_text
    assert "Conclusion paragraph." in res.extracted_text


def test_docx_empty_document(tmp_path: Path) -> None:
    docx_path = tmp_path / "empty.docx"
    document = docx.Document()
    document.save(str(docx_path))

    results = load_document(docx_path, document_id="doc8", document_name="empty.docx")
    assert len(results) == 1
    assert results[0].extraction_status == "empty"


def test_docx_corrupted(tmp_path: Path) -> None:
    docx_path = tmp_path / "corrupted.docx"
    docx_path.write_bytes(b"Not a valid zip or docx file")

    results = load_document(docx_path, document_id="doc9", document_name="corrupted.docx")
    assert len(results) == 1
    assert results[0].extraction_status == "failed"


# ---------------------------------------------------------------------------
# C. TXT Extraction Tests
# ---------------------------------------------------------------------------
def test_txt_normal_and_line_endings(tmp_path: Path) -> None:
    txt_path = tmp_path / "notes.txt"
    txt_path.write_bytes(b"Line one\r\nLine two\rLine three\n")

    results = load_document(txt_path, document_id="doc10", document_name="notes.txt")
    assert len(results) == 1
    assert results[0].extraction_status == "success"
    assert "Line one" in results[0].extracted_text
    assert "Line three" in results[0].extracted_text


def test_txt_utf8_bom(tmp_path: Path) -> None:
    txt_path = tmp_path / "bom.txt"
    txt_path.write_bytes(b"\xef\xbb\xbfHello with BOM")

    results = load_document(txt_path, document_id="doc11", document_name="bom.txt")
    assert len(results) == 1
    assert results[0].extraction_status == "success"
    assert results[0].extracted_text == "Hello with BOM"
    assert not results[0].extracted_text.startswith("\ufeff")


def test_txt_empty_file(tmp_path: Path) -> None:
    txt_path = tmp_path / "empty.txt"
    txt_path.write_bytes(b"")

    results = load_document(txt_path, document_id="doc12", document_name="empty.txt")
    assert len(results) == 1
    assert results[0].extraction_status == "empty"


def test_txt_invalid_encoding(tmp_path: Path) -> None:
    txt_path = tmp_path / "bad_encoding.txt"
    # Bytes undefined in cp1252 and invalid in UTF-8
    txt_path.write_bytes(b"\x80\x81\x8d\x8f\x90\x9d")

    results = load_document(txt_path, document_id="doc13", document_name="bad_encoding.txt")
    assert len(results) == 1
    assert results[0].extraction_status == "failed"
    assert "encoding" in (results[0].error_message or "").lower()


# ---------------------------------------------------------------------------
# D. CSV Extraction Tests
# ---------------------------------------------------------------------------
def test_csv_normal_headers_and_rows(tmp_path: Path) -> None:
    csv_path = tmp_path / "employees.csv"
    csv_path.write_text("name,role,year\nAlice,Engineer,2024\nBob,Architect,2025\n", encoding="utf-8")

    results = load_document(csv_path, document_id="doc14", document_name="employees.csv")
    assert len(results) == 1
    res = results[0]
    assert res.extraction_status == "success"
    assert res.file_type == "csv"
    assert "Columns: name | role | year" in res.extracted_text
    assert "name=Alice | role=Engineer | year=2024" in res.extracted_text
    assert "name=Bob | role=Architect | year=2025" in res.extracted_text


def test_csv_empty(tmp_path: Path) -> None:
    csv_path = tmp_path / "empty.csv"
    csv_path.write_text("", encoding="utf-8")

    results = load_document(csv_path, document_id="doc15", document_name="empty.csv")
    assert len(results) == 1
    assert results[0].extraction_status == "empty"


def test_csv_encoding_issue(tmp_path: Path) -> None:
    csv_path = tmp_path / "bad_enc.csv"
    csv_path.write_bytes(b"col1,col2\n\x80\x81,\x8d\x8f\n")

    results = load_document(csv_path, document_id="doc16", document_name="bad_enc.csv")
    assert len(results) == 1
    assert results[0].extraction_status == "failed"


def test_csv_malformed(tmp_path: Path) -> None:
    csv_path = tmp_path / "malformed.csv"
    # Inconsistent column counts trigger Pandas ParserError with on_bad_lines="error"
    csv_path.write_text("a,b\n1,2\n3,4,5,6\n", encoding="utf-8")

    results = load_document(csv_path, document_id="doc17", document_name="malformed.csv")
    assert len(results) == 1
    assert results[0].extraction_status == "failed"
    assert "malformed" in (results[0].error_message or "").lower()


# ---------------------------------------------------------------------------
# E. XLSX Extraction Tests
# ---------------------------------------------------------------------------
def test_xlsx_single_worksheet(tmp_path: Path) -> None:
    xlsx_path = tmp_path / "single.xlsx"
    wb = openpyxl.Workbook()
    ws = wb.active
    ws.title = "Metrics"
    ws.append(["Metric", "Value"])
    ws.append(["Accuracy", 0.98])
    wb.save(str(xlsx_path))
    wb.close()

    results = load_document(xlsx_path, document_id="doc18", document_name="single.xlsx")
    assert len(results) == 1
    res = results[0]
    assert res.extraction_status == "success"
    assert res.sheet_name == "Metrics"
    assert "Columns: Metric | Value" in res.extracted_text
    assert "Metric=Accuracy | Value=0.98" in res.extracted_text


def test_xlsx_multiple_worksheets_and_empty_sheet(tmp_path: Path) -> None:
    xlsx_path = tmp_path / "multi.xlsx"
    wb = openpyxl.Workbook()
    ws1 = wb.active
    ws1.title = "Sales"
    ws1.append(["Quarter", "Revenue"])
    ws1.append(["Q1", 120000])

    ws2 = wb.create_sheet("Expenses")
    ws2.append(["Category", "Amount"])
    ws2.append(["Cloud", 4500])

    wb.create_sheet("BlankSheet")
    wb.save(str(xlsx_path))
    wb.close()

    results = load_document(xlsx_path, document_id="doc19", document_name="multi.xlsx")
    assert len(results) == 3

    by_sheet = {r.sheet_name: r for r in results}
    assert by_sheet["Sales"].extraction_status == "success"
    assert "Quarter=Q1 | Revenue=120000" in by_sheet["Sales"].extracted_text

    assert by_sheet["Expenses"].extraction_status == "success"
    assert "Category=Cloud | Amount=4500" in by_sheet["Expenses"].extracted_text

    assert by_sheet["BlankSheet"].extraction_status == "empty"


def test_xlsx_corrupted(tmp_path: Path) -> None:
    xlsx_path = tmp_path / "corrupted.xlsx"
    xlsx_path.write_bytes(b"PK-corrupted-excel-payload")

    results = load_document(xlsx_path, document_id="doc20", document_name="corrupted.xlsx")
    assert len(results) == 1
    assert results[0].extraction_status == "failed"
