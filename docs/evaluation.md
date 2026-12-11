# RAG Evaluation Framework (`app/evaluation/`)

DocuMind AI includes a deterministic, reproducible RAG evaluation suite covering **PDF, DOCX, TXT, CSV, and XLSX** documents.

## Evaluated Metrics

### Retrieval Metrics (`app/evaluation/retrieval_metrics.py`)
- **Precision@K:** Fraction of top-K retrieved documents/chunks belonging to the ground-truth relevant set.
- **Recall@K:** Fraction of expected relevant targets recovered in the top-K results.
- **Mean Reciprocal Rank (MRR):** Average of `1 / rank` for the first relevant match.
- **Hit Rate@K:** Share of answerable queries with at least one relevant match in top-K.
- **nDCG@K:** Binary Normalized Discounted Cumulative Gain evaluating ranking quality.

### Answer & Grounding Metrics (`app/evaluation/answer_metrics.py`)
- **Citation Correctness:** Checks whether cited chunks belong to retrieved chunks and cover expected document names / page numbers.
- **Context & Answer Relevance / Faithfulness:** Lexical overlap proxies measuring whether retrieved chunks cover query terms and whether generated answers use terms grounded in retrieved context.
- **No-Answer Accuracy:** Verifies unanswerable questions return `status="no_answer"` instead of fabricating answers.

> **Important Limitation:** Automated lexical overlap and citation verification scores are engineering regression signals—not objective human-level truth judgments or LLM semantic equivalence.

## Running Evaluation on Windows 11 PowerShell

```powershell
cd "d:\RAG Model\documind-ai"
.\.venv\Scripts\python.exe scripts\run_evaluation.py
```

Or via API (authenticated): `POST /api/evaluation/run` or the **Run Evaluation** button inside **Settings** on the dashboard. Reports are saved as JSON under `data/eval_reports/`.
