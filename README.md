# DocuMind AI — Phases 1–5: Production-Ready Multi-Document RAG Platform

DocuMind AI is a modular, multi-document AI chatbot platform:
- **Phase 1:** Multi-document upload, validation, extraction (PDF, DOCX, TXT, CSV, XLSX), text cleaning, paragraph-aware chunking, and document metadata storage.
- **Phase 2:** Local vector embeddings (`sentence-transformers/all-MiniLM-L6-v2`, 384-D), persistent **ChromaDB** vector storage (`chroma_db/`, collection `documind_knowledge`), indexing/re-indexing, and semantic search.
- **Phase 3:** Full **Retrieval-Augmented Generation (RAG)** pipeline powered by **Groq**, bounded context assembly, exact source citations, no-answer handling, prompt-injection defense, and SQLite conversation memory (`data/chat_history.db`).
- **Phase 4:** Complete dark-themed AI SaaS dashboard built with modular HTML5, CSS3, and ES-module JavaScript connected to the FastAPI backend.
- **Phase 5:** Hybrid search (**ChromaDB + BM25 + Reciprocal Rank Fusion**), local Cross-Encoder reranking (`cross-encoder/ms-marco-MiniLM-L-6-v2`), follow-up query transformation, local scanned-PDF **Tesseract OCR**, SHA-256 duplicate detection, **RAG Evaluation Framework** (`app/evaluation/`), **Argon2id Authentication & Multi-User Ownership Isolation**, operational metrics, ZIP backup/restore, and Docker deployment configuration.

---

## How the RAG Pipeline Works (Beginner-Friendly Overview)

Instead of letting an AI guess answers from general memory, **Retrieval-Augmented Generation (RAG)** grounds every answer in *your* uploaded files:

1. **Question Embedding:** When you ask a question, DocuMind AI converts it into a 384-dimensional vector using the local `all-MiniLM-L6-v2` model.
2. **Semantic Retrieval:** ChromaDB finds the top-k most relevant document chunks across your indexed knowledge base (or within selected documents) using cosine distance.
3. **Relevance Filtering & No-Answer Guard:** Chunks with cosine distance greater than `RAG_SIMILARITY_THRESHOLD` (default `0.85`) are filtered out. If no relevant context remains, DocuMind AI returns a clear no-answer message without wasting a Groq API call.
4. **Context Building:** Relevant chunks are deduplicated and assembled up to `MAX_CONTEXT_CHARS` (`6000`) while preserving document names, page numbers, worksheet names, and chunk IDs.
5. **Grounded Groq Generation:** The system prompt instructs the Groq LLM to answer strictly using `<document_context>`, treat retrieved text as **untrusted data** (ignoring embedded prompt-injection attempts), preserve exact numbers/dates/terms, and highlight conflicting sources.
6. **Citations & Memory:** The response returns the grounded answer plus exact `sources` metadata, and saves both turns in SQLite (`data/chat_history.db`) for follow-up questions.

---

## Technology Stack

- **Python 3.11**
- **FastAPI** & **Uvicorn**
- **Groq Python SDK** (`groq`)
- **Sentence Transformers** (`sentence-transformers/all-MiniLM-L6-v2`) & **NumPy**
- **ChromaDB** (`PersistentClient`)
- **SQLite** (built-in `sqlite3` for conversation memory)
- **PyMuPDF**, **python-docx**, **Pandas**, **OpenPyXL**
- **Pydantic Settings**, **python-dotenv**, **python-multipart**
- **pytest** & **httpx**

---

## Project Folder Structure

```text
documind-ai/
│
├── app/
│   ├── __init__.py
│   ├── main.py
│   ├── config.py
│   ├── schemas.py
│   │
│   ├── ingestion/
│   │   ├── __init__.py
│   │   ├── document_loader.py
│   │   ├── text_cleaner.py
│   │   ├── text_splitter.py
│   │   └── pipeline.py
│   │
│   ├── rag/
│   │   ├── __init__.py
│   │   ├── bm25_store.py
│   │   ├── embeddings.py
│   │   ├── vector_store.py
│   │   ├── indexing_service.py
│   │   ├── hybrid_retriever.py
│   │   ├── reranker.py
│   │   ├── query_transformer.py
│   │   ├── retrieval_service.py
│   │   ├── context_builder.py
│   │   ├── llm.py
│   │   ├── verifier.py
│   │   ├── chat_memory.py
│   │   └── pipeline.py
│   │
│   ├── evaluation/
│   │   ├── __init__.py
│   │   ├── dataset.py
│   │   ├── retrieval_metrics.py
│   │   ├── answer_metrics.py
│   │   └── evaluator.py
│   │
│   ├── security/
│   │   ├── __init__.py
│   │   ├── auth.py
│   │   └── rate_limiter.py
│   │
│   ├── backup.py
│   ├── monitoring.py
│   │
│   ├── templates/
│   │   └── index.html
│   │
│   └── static/
│       ├── css/
│       │   ├── style.css
│       │   ├── components.css
│       │   └── responsive.css
│       └── js/
│           ├── app.js
│           ├── api.js
│           ├── utils.js
│           ├── dashboard.js
│           ├── documents.js
│           ├── indexing.js
│           ├── search.js
│           ├── chat.js
│           ├── history.js
│           └── settings.js
│
├── uploads/
├── backups/
├── data/
│   ├── documents/
│   ├── eval_reports/
│   ├── auth.db
│   └── chat_history.db
├── chroma_db/
├── docs/
├── scripts/
│   ├── backup_restore.py
│   └── run_evaluation.py
├── tests/
│   ├── __init__.py
│   ├── test_document_loader.py
│   ├── test_text_cleaner.py
│   ├── test_text_splitter.py
│   ├── test_api.py
│   ├── test_embeddings.py
│   ├── test_vector_store.py
│   ├── test_indexing_and_search.py
│   ├── test_llm_and_context.py
│   ├── test_chat_memory_and_rag.py
│   ├── test_phase4_endpoints.py
│   ├── test_advanced_rag_and_ocr.py
│   ├── test_evaluation.py
│   └── test_security_and_backup.py
│
├── .env
├── .env.example
├── .gitignore
├── .dockerignore
├── Dockerfile
├── docker-compose.yml
├── requirements.txt
└── README.md
```

---

## Windows 11 Setup Guide (PowerShell)

### 1. Create & Activate Virtual Environment

```powershell
cd "d:\RAG Model\documind-ai"
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```

### 2. Install Dependencies

```powershell
python -m pip install --upgrade pip
pip install -r requirements.txt
```

### 3. Configure Environment Variables & Groq API Key

1. Copy `.env.example` to `.env` if needed:
   ```powershell
   Copy-Item .env.example .env
   ```
2. Create an API key in the [Groq Console](https://console.groq.com/) and set `GROQ_API_KEY` in `.env`.
3. Set `GROQ_MODEL` to a model enabled on your Groq account (for example `openai/gpt-oss-120b` or `llama-3.3-70b-versatile`). DocuMind AI never silently substitutes an unavailable model.

Key Phase 3 variables in `.env`:

| Variable | Default | Description |
|---|---|---|
| `GROQ_API_KEY` | *(required for chat)* | Groq API key (loaded server-side only; never exposed to browser) |
| `GROQ_MODEL` | `llama-3.3-70b-versatile` | Groq-hosted LLM model ID |
| `GROQ_TEMPERATURE` | `0.2` | Low sampling temperature for factual Q&A |
| `GROQ_MAX_TOKENS` | `1024` | Maximum generated output tokens |
| `GROQ_TIMEOUT_SECONDS` | `30` | Timeout for Groq API requests |
| `RAG_TOP_K` | `5` | Number of chunks retrieved per question |
| `RAG_SIMILARITY_THRESHOLD` | `0.85` | Max cosine distance allowed for relevant chunks (`0.0`–`2.0`) |
| `MAX_CONTEXT_CHARS` | `6000` | Maximum character budget for assembled retrieval context |
| `CHAT_HISTORY_LIMIT` | `6` | Maximum recent conversation turns sent for follow-up understanding |
| `CHAT_MAX_INPUT_CHARS` | `2000` | Maximum allowed length of a user question |
| `CHAT_DB_PATH` | `data/chat_history.db` | SQLite database storing isolated conversation histories |
| `HYBRID_SEARCH_ENABLED` | `true` | Enable ChromaDB Dense + BM25 Reciprocal Rank Fusion |
| `RERANKER_ENABLED` | `true` | Enable local Cross-Encoder reranking (`ms-marco-MiniLM-L-6-v2`) |
| `OCR_ENABLED` | `true` | Enable local Tesseract OCR for scanned PDF pages |
| `AUTH_ENABLED` | `true` | Enable Argon2id authentication & per-user ownership isolation |
| `AUTH_SECRET_KEY` | *(recommended)* | Persistent HMAC signing secret for user session tokens |
| `BACKUP_DIR` | `backups` | Directory storing ZIP backup snapshots |

---

## Running the Application

```powershell
cd "d:\RAG Model\documind-ai"
.\.venv\Scripts\Activate.ps1
uvicorn app.main:app --host 127.0.0.1 --port 8000 --reload
```

- **Dashboard & AI Chat UI:** `http://127.0.0.1:8000/`
- **Swagger UI (OpenAPI):** `http://127.0.0.1:8000/docs`
- **Health Check:** `http://127.0.0.1:8000/health`

---

## API Endpoints Summary

### Phase 1 — Ingestion
- `GET /`, `GET /health`
- `POST /api/documents/upload`, `GET /api/documents`, `GET /api/documents/{document_id}`, `GET /api/documents/{document_id}/chunks`, `DELETE /api/documents/{document_id}`

### Phase 2 — Indexing & Semantic Search
- `POST /api/indexing/{document_id}`, `POST /api/indexing/all`, `GET /api/indexing/status`, `DELETE /api/indexing/{document_id}`
- `POST /api/search`, `GET /api/search/document/{document_id}`, `GET /api/vector-store/stats`

### Phase 3 — RAG Chat & Conversation Memory
| Method | Endpoint | Description |
|---|---|---|
| `POST` | `/api/chat` | Ask a question (`question`, optional `conversation_id`, `document_ids`, `top_k`, `similarity_threshold`) |
| `POST` | `/api/chat/new` | Create a new isolated conversation |
| `GET` | `/api/chat/conversations` | List saved conversations |
| `GET` | `/api/chat/history/{conversation_id}` | Retrieve full message history and citations |
| `POST` | `/api/chat/clear/{conversation_id}` | Clear messages while preserving the conversation |
| `PATCH` | `/api/chat/conversations/{conversation_id}` | Rename a saved conversation |
| `DELETE` | `/api/chat/conversations/{conversation_id}` | Delete a conversation and its history |
| `GET` | `/api/llm/status` | Check Groq readiness and configured model (never exposes API key) |
| `GET` | `/api/settings` | Read safe public application settings (no secrets or server paths) |
| `PATCH` | `/api/settings` | Update safe runtime RAG/LLM tuning parameters |

---

## Phase 4 Dashboard & Frontend Architecture

- **Application Shell (`#dashboard`, `#chat`, `#documents`, `#documents/<id>`, `#search`, `#indexing`, `#history`, `#settings`):** Collapsible left navigation sidebar, responsive mobile drawer, and top bar with live document count, Vector DB status, Groq status, breadcrumbs, and Swagger/ReDoc menu.
- **Dashboard Overview (`dashboard.js`):** Live metrics from `/api/documents`, `/api/indexing/status`, `/api/vector-store/stats`, `/api/chat/conversations`, and `/api/llm/status`, plus recent documents, conversations, indexing activity, and quick action buttons.
- **Document Library & 4-Tab Details (`documents.js`):** Drag-and-drop & browse multi-file upload with XHR upload progress bar, name search, format/status filtering, sorting, pagination, confirmation dialogs, and dedicated Document Details view (`Overview`, `Extracted Text`, `Chunks`, `Metadata`).
- **Indexing Console (`indexing.js`):** Batch `Index All Documents`, single-document `Index`/`Re-index`, `Remove Vectors`, and real-time vector store counts.
- **Semantic Search (`search.js`):** Natural-language search with document/format/top-k filters, cosine distance explanation, and direct links to Document Details.
- **AI Document Chat (`chat.js`):** 3-pane chat workspace with conversation search/switch/delete, XSS-safe Markdown rendering (code blocks, lists, bold/inline code), clickable source citation chips, document scope checkboxes, Enter-to-send / Shift+Enter newline, and duplicate-submit protection.
- **Conversation History (`history.js`) & Settings (`settings.js`):** Search, open, rename, or delete saved conversations; inspect safe system metadata and tune runtime RAG/LLM parameters without exposing `GROQ_API_KEY`.
- **Responsive Design (`responsive.css`):** Adapts across desktop (`>1200px`), laptop/tablet (`<=1200px` / `<=960px`), and mobile (`<=768px`) viewports without horizontal overflow.

---

## Source Citations, Follow-ups & No-Answer Behavior

- **Source Citations:** Every `success` response includes structured `sources` (`document_id`, `document_name`, `chunk_id`, `chunk_index`, plus `page_number` for PDF or `sheet_name` for XLSX when available). Only chunks actually included in the prompt context are cited.
- **Conversation Memory:** Each conversation uses a unique 32-character hex ID stored in `data/chat_history.db`. Follow-up questions (e.g., *"Give me an example."*) use recent history for retrieval disambiguation and conversational continuity while keeping retrieved documents as the sole source of factual evidence.
- **No-Answer Handling:** When no retrieved chunks meet `RAG_SIMILARITY_THRESHOLD`, `/api/chat` returns `status: "no_answer"` with `"I couldn't find sufficient information about this question in your uploaded documents. Please upload a relevant document or ask a question related to your documents."` without calling Groq.

---

## Executing Automated Tests

Run the full `pytest` suite from `documind-ai/`:

```powershell
cd "d:\RAG Model\documind-ai"
.\.venv\Scripts\Activate.ps1
pytest -v
```

---

## Troubleshooting

- **`503 Service Unavailable` on `/api/chat`:** Verify `GROQ_API_KEY` is set in `.env` (not left as `your_actual_groq_api_key`) and restart Uvicorn.
- **`502 Bad Gateway` mentioning unavailable model:** Check `GROQ_MODEL` in `.env` against the models enabled on your Groq account.
- **No-answer returned for a valid question:** Confirm documents are uploaded **and** indexed (`Index All Documents`), or relax `RAG_SIMILARITY_THRESHOLD` (e.g., `0.95`) in `.env`.
- **Rate limit (`429`) or timeout (`504`):** Wait briefly and retry, or increase `GROQ_TIMEOUT_SECONDS`.

---

### Phase 5 — Auth, Evaluation, Metrics & Backups
| Method | Endpoint | Description |
|---|---|---|
| `POST` | `/api/auth/register` | Register user (Argon2id hash, sets session cookie & CSRF token) |
| `POST` | `/api/auth/login` | Sign in and obtain signed cookie/Bearer token |
| `POST` | `/api/auth/logout` | Revoke active token and clear session cookies |
| `GET` | `/api/auth/me` | Return auth status and current user profile |
| `POST` | `/api/evaluation/run` | Execute reproducible 5-format RAG evaluation benchmark |
| `GET` | `/api/metrics` | Inspect safe operational telemetry and average latencies |
| `POST` | `/api/backup/create` | Create ZIP backup of uploads, SQLite DBs & ChromaDB |
| `GET` | `/api/backup/list` | List backup snapshots |
| `POST` | `/api/backup/restore/{backup_name}` | Safely restore from ZIP archive (with Zip-Slip protection) |

---

## Documentation Guides

Detailed Phase 5 architecture and operational documentation lives in `docs/`:
- [Architecture Overview](docs/architecture.md)
- [Advanced RAG (Hybrid Search, Reranking, Query Transform, OCR)](docs/advanced-rag.md)
- [RAG Evaluation Framework](docs/evaluation.md)
- [Security & Multi-User Isolation](docs/security.md)
- [Production & Docker Deployment](docs/deployment.md)
- [Backup & Restore Procedures](docs/backup-and-restore.md)
- [Troubleshooting (Windows 11, Tesseract, Groq)](docs/troubleshooting.md)

---

## Known Limitations & Operational Notes

- **Local Tesseract Binary Required for Scanned PDFs:** `pytesseract` delegates OCR to a local Tesseract executable (`C:\Program Files\Tesseract-OCR\tesseract.exe` on Windows 11, or `tesseract-ocr` inside the Docker image). If not installed locally on Windows, scanned image-only PDFs cleanly report `ocr_required` without failing text-based PDFs.
- **Single-Worker Embedded Storage:** Keep Uvicorn at `--workers 1` when using local embedded ChromaDB, SQLite, and the in-memory sliding-window rate limiter.
- **Evaluation Metric Scope:** Automated lexical overlap metrics are regression proxies, not human truth judgments.
