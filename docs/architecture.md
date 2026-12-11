# DocuMind AI Architecture

DocuMind AI is a modular, five-phase Retrieval-Augmented Generation (RAG) web application built with **FastAPI**, **Sentence Transformers**, **ChromaDB**, **BM25 (`rank-bm25`)**, **Cross-Encoder Reranking**, and **Groq LLMs**, backed by persistent **SQLite** databases and filesystem storage.

## High-Level System Architecture

```text
Browser SPA (HTML5 / CSS3 / Modular ES Modules)
   │  HttpOnly Signed Session Cookie + X-CSRF-Token (or Bearer Token)
   ▼
FastAPI Backend (app/main.py)
   ├── Security & Middleware: CORS, Security Headers/CSP, Body Size Guard, RateLimiter, AuthStore (Argon2id)
   ├── Phase 1 Ingestion (app/ingestion/):
   │     ├── document_loader.py  -> PDF (PyMuPDF + local Tesseract OCR), DOCX, TXT, CSV, XLSX
   │     ├── text_cleaner.py     -> Whitespace/line normalization, structure & number preservation
   │     ├── text_splitter.py    -> Paragraph-aware overlapping chunker (1000 / 150 chars)
   │     └── pipeline.py         -> SHA-256 duplicate detection, metadata persistence (data/documents/)
   ├── Phase 2 Indexing & Search (app/rag/):
   │     ├── embeddings.py       -> sentence-transformers/all-MiniLM-L6-v2 (384-D, CPU/CUDA)
   │     ├── vector_store.py     -> ChromaDB PersistentClient (chroma_db/, documind_knowledge, cosine)
   │     ├── bm25_store.py       -> BM25Okapi keyword index over owner-scoped indexed chunks
   │     ├── hybrid_retriever.py -> Dense + BM25 Reciprocal Rank Fusion (RRF)
   │     ├── reranker.py         -> Cross-Encoder (cross-encoder/ms-marco-MiniLM-L-6-v2)
   │     └── retrieval_service.py-> Unified search facade with owner & metadata filtering
   ├── Phase 3 & 5 RAG Pipeline (app/rag/):
   │     ├── query_transformer.py-> Query normalization, follow-up resolution, optional LLM rewrite
   │     ├── context_builder.py  -> Sentence-boundary-aware context selection & metadata preservation
   │     ├── llm.py              -> Groq Python SDK client (temperature=0.2, configurable model)
   │     ├── verifier.py         -> Post-generation citation & lexical evidence verification
   │     └── chat_memory.py      -> SQLite conversation & selected-document filter persistence
   ├── Phase 5 Evaluation & Ops:
   │     ├── app/evaluation/     -> Precision@K, Recall@K, MRR, Hit@K, nDCG@K, Answer/Citation metrics
   │     ├── app/monitoring.py   -> Thread-safe latency & counter telemetry (/api/metrics)
   │     └── app/backup.py       -> Safe ZIP backup & restore with Zip-Slip protection
```

## Persistent Data Layout

- `uploads/` — Safely stored original uploaded files prefixed with unique document IDs.
- `data/documents/*.json` — Document metadata, SHA-256 hashes, OCR flags, and extracted chunks.
- `data/chat_history.db` — SQLite tables (`conversations`, `messages`) with `owner_id` isolation.
- `data/auth.db` — SQLite tables (`users`, `revoked_tokens`) storing Argon2id hashes.
- `chroma_db/` — Persistent ChromaDB vector store (`documind_knowledge` collection).
- `backups/` — Timestamped ZIP snapshots generated manually or via `/api/backup/create`.
