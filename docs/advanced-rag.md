# Advanced RAG Pipeline (`DocuMind AI Phase 5`)

Phase 5 upgrades the retrieval and answer-generation pipeline from pure dense vector lookup to a multi-stage hybrid RAG workflow while reusing the existing `all-MiniLM-L6-v2` embeddings and `documind_knowledge` ChromaDB collection.

## 1. Query Transformation (`app/rag/query_transformer.py`)

- Normalizes whitespace cleanly while preserving technical terms and error codes.
- Detects short or anaphoric follow-ups (e.g., `"Give me its advantages."`, `"What about pricing?"`) and resolves them deterministically using recent user turns—or optionally via Groq (`QUERY_REWRITE_USE_LLM=true`) without altering the original user question shown in chat history.
- Supports optional multi-query retrieval (`MULTI_QUERY_ENABLED=true`) when a rewritten query differs from the normalized query.

## 2. Hybrid Retrieval + Reciprocal Rank Fusion (`app/rag/bm25_store.py`, `app/rag/hybrid_retriever.py`)

- **Dense Retrieval:** Embeds the query via `sentence-transformers/all-MiniLM-L6-v2` (384-D) and queries ChromaDB filtered by `owner_id` (and optional `document_ids` / `file_type`).
- **Keyword Retrieval (`rank-bm25`):** Builds an in-memory BM25Okapi index over owner-scoped indexed chunks, filtering common English stopwords so rare identifiers, product codes, and exact numbers match accurately.
- **Reciprocal Rank Fusion (RRF):** Combines both ranked lists using:
  $$\text{RRF}(c) = \frac{w_{\text{dense}}}{k + \text{rank}_{\text{dense}}(c)} + \frac{w_{\text{bm25}}}{k + \text{rank}_{\text{bm25}}(c)}$$
  Default weights (`HYBRID_DENSE_WEIGHT=0.6`, `HYBRID_BM25_WEIGHT=0.4`, `RRF_K=60`) deduplicate by `chunk_id` and preserve source metadata (`page_number`, `sheet_name`, `cosine_distance`, `bm25_score`, `rrf_score`).

## 3. Cross-Encoder Reranking (`app/rag/reranker.py`)

- Loads `cross-encoder/ms-marco-MiniLM-L-6-v2` **once** per `(model_name, device)` and caches it in memory (CPU by default, `RERANKER_ENABLED=true`).
- Scores `(query, chunk_text)` pairs in configurable batches (`RERANKER_BATCH_SIZE=16`) and sorts candidates by descending reranker logit score.
- **Important Interpretation Note:** Cross-encoder scores are unbounded ranking logits used strictly for relative ordering—not calibrated probabilities or factual confidence scores.
- Falls back cleanly to RRF ordering if disabled or if model weights are unavailable offline.

## 4. Scanned PDF OCR (`app/ingestion/ocr.py` & `document_loader.py`)

- Text-based PDF pages (`>= OCR_MIN_TEXT_CHARS`, default `20`) skip OCR for speed.
- Image-only or sparse PDF pages trigger PyMuPDF raster rendering (`OCR_DPI=200`) and local **Tesseract OCR** (`pytesseract`) without uploading private documents to external OCR APIs.
- If Tesseract is missing or disabled (`OCR_ENABLED=false`), pages are explicitly marked `ocr_required` rather than silently succeeding with blank text.

## 5. Context Selection & Answer Verification (`context_builder.py`, `verifier.py`)

- Context assembly deduplicates chunks, preserves full source headers (`Document`, `Document ID`, `Chunk ID`, `Chunk Index`, `Page`/`Worksheet`), and trims overly long chunks at sentence boundaries within `MAX_CONTEXT_CHARS`.
- Post-generation verification confirms that all returned citations correspond to actual retrieved chunks and checks lexical grounding before returning `AnswerVerification`.
