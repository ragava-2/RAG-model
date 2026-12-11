# Troubleshooting Guide (`DocuMind AI`)

## 1. Tesseract OCR Not Found on Windows 11

- **Symptom:** Scanned image-only PDFs finish with status `ocr_required` and message `"Tesseract OCR is not installed..."`.
- **Resolution:**
  1. Download and install Tesseract OCR for Windows 11 into `C:\Program Files\Tesseract-OCR\tesseract.exe`.
  2. Verify from PowerShell:
     ```powershell
     & "C:\Program Files\Tesseract-OCR\tesseract.exe" --version
     ```
  3. Optionally set `TESSERACT_CMD="C:\Program Files\Tesseract-OCR\tesseract.exe"` in `.env` and restart Uvicorn.
  4. Re-upload scanned PDFs with **Replace duplicates** enabled (or upload new scans).

## 2. Groq Model Unavailable / Authentication Error

- **Symptom:** `/api/chat` returns HTTP `503` or `401` when querying Groq.
- **Resolution:** Verify `GROQ_API_KEY` in `.env` has no extra quotes/whitespace and verify `GROQ_MODEL` is active on your Groq account (for example `openai/gpt-oss-120b` or another enabled model in your Groq console). DocuMind AI intentionally does not silently swap models.

## 3. Slow First Search / First Rerank

- **Cause:** On first startup or first reranked query, `sentence-transformers/all-MiniLM-L6-v2` (~90 MB) and `cross-encoder/ms-marco-MiniLM-L-6-v2` (~90 MB) download from Hugging Face and initialize in memory once. Subsequent requests reuse the cached models.
- **Workaround:** Set `RERANKER_ENABLED=false` in `.env` or runtime Settings if minimal memory/latency is preferred.

## 4. `403 CSRF Token Missing or Mismatch`

- **Cause:** A cookie-authenticated mutating request (`POST`/`PATCH`/`DELETE`) omitted the `X-CSRF-Token` header.
- **Resolution:** Use `Authorization: Bearer <token>` for scripts/Swagger API testing, or include the `csrf_token` returned at login in `X-CSRF-Token`.

## 5. `401` Session Expired After Server Restart

- **Cause:** `AUTH_SECRET_KEY` was empty in `.env`, so an ephemeral signing key was generated on startup.
- **Resolution:** Set a persistent `AUTH_SECRET_KEY` value in `.env`.
