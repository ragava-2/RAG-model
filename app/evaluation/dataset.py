"""Reproducible multi-format RAG evaluation dataset loader and default benchmark."""

from __future__ import annotations

import json
from pathlib import Path

from app.schemas import EvalCase

# Reproducible multi-format sample corpus covering PDF, DOCX, TXT, CSV, and XLSX
DEFAULT_EVAL_DOCUMENTS: list[dict[str, object]] = [
    {
        "filename": "Machine_Learning.pdf",
        "file_type": "pdf",
        "pages": [
            "Page 1: Machine learning enables systems to learn patterns from historical data.",
            "Page 2: Supervised learning trains models on labeled input-output pairs, such as spam filtering and housing price prediction. Key advantages include measurable accuracy and clear evaluation benchmarks.",
        ],
    },
    {
        "filename": "Python_Notes.docx",
        "file_type": "docx",
        "paragraphs": [
            "Python is widely adopted in machine learning and AI engineering because of libraries such as scikit-learn, NumPy, pandas, and PyTorch.",
            "FastAPI is used to expose machine learning inference pipelines as typed REST APIs.",
        ],
    },
    {
        "filename": "AI_Research.txt",
        "file_type": "txt",
        "text": (
            "Retrieval-Augmented Generation (RAG) combines dense vector search with keyword BM25 matching "
            "and cross-encoder reranking to ground large language model responses in source documents."
        ),
    },
    {
        "filename": "Student_Data.csv",
        "file_type": "csv",
        "text": "student,course,grade\nAlice,Machine Learning,96\nBob,Python Programming,91\nCara,Deep Learning,94\n",
    },
    {
        "filename": "Deep_Learning.xlsx",
        "file_type": "xlsx",
        "sheets": {
            "Benchmarks": [
                ["Architecture", "UseCase", "Score"],
                ["Transformer", "Self-attention sequence modeling for NLP and RAG", 0.97],
                ["CNN", "Convolutional feature extraction for images", 0.93],
            ]
        },
    },
]


def build_default_eval_dataset() -> list[EvalCase]:
    """Return a balanced, reproducible evaluation suite across all 5 document formats."""
    return [
        EvalCase(
            case_id="eval_pdf_page_specific",
            question="What is supervised learning and what are its advantages?",
            expected_document_names=["Machine_Learning.pdf"],
            expected_page_number=2,
            reference_answer="Supervised learning trains models on labeled input-output pairs, offering measurable accuracy and clear evaluation benchmarks.",
            answerable=True,
        ),
        EvalCase(
            case_id="eval_docx_python",
            question="Why is Python widely adopted in machine learning?",
            expected_document_names=["Python_Notes.docx"],
            reference_answer="Python is widely adopted because of libraries such as scikit-learn, NumPy, pandas, and PyTorch.",
            answerable=True,
        ),
        EvalCase(
            case_id="eval_txt_rag",
            question="How does Retrieval-Augmented Generation combine search methods?",
            expected_document_names=["AI_Research.txt"],
            reference_answer="RAG combines dense vector search with keyword BM25 matching and cross-encoder reranking to ground responses.",
            answerable=True,
        ),
        EvalCase(
            case_id="eval_csv_lookup",
            question="What grade did Alice receive in Machine Learning?",
            expected_document_names=["Student_Data.csv"],
            reference_answer="Alice received a grade of 96 in Machine Learning.",
            answerable=True,
        ),
        EvalCase(
            case_id="eval_xlsx_sheet",
            question="What is the Transformer architecture score and use case?",
            expected_document_names=["Deep_Learning.xlsx"],
            reference_answer="Transformer achieves a score of 0.97 for self-attention sequence modeling in NLP and RAG.",
            answerable=True,
        ),
        EvalCase(
            case_id="eval_multidoc",
            question="How do Python libraries and RAG retrieval work together across machine learning pipelines?",
            expected_document_names=["Python_Notes.docx", "AI_Research.txt"],
            reference_answer="Python provides ML libraries and FastAPI REST APIs while RAG combines dense vector search, BM25, and reranking.",
            answerable=True,
        ),
        EvalCase(
            case_id="eval_followup",
            question="Give me an example of it.",
            expected_document_names=["Machine_Learning.pdf"],
            expected_page_number=2,
            reference_answer="Examples of supervised learning include spam filtering and housing price prediction.",
            answerable=True,
            conversation_followup_from="eval_pdf_page_specific",
        ),
        EvalCase(
            case_id="eval_unanswerable",
            question="What is the capital of Japan and its population in 1990?",
            expected_document_names=[],
            reference_answer="",
            answerable=False,
        ),
    ]


def save_eval_dataset(cases: list[EvalCase], target_path: Path) -> Path:
    """Persist an evaluation dataset as formatted JSON."""
    target_path.parent.mkdir(parents=True, exist_ok=True)
    payload = [c.model_dump() for c in cases]
    target_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return target_path


def load_eval_dataset(path: Path) -> list[EvalCase]:
    """Load an evaluation dataset from a JSON file."""
    raw = json.loads(Path(path).read_text(encoding="utf-8"))
    return [EvalCase.model_validate(item) for item in raw]
