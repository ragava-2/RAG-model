# Production Deployment Guide (`DocuMind AI`)

DocuMind AI requires **persistent block storage** because it stores uploaded files (`uploads/`), SQLite databases (`data/`), backups (`backups/`), and ChromaDB HNSW vector indexes (`chroma_db/`) locally on disk.

> **Do NOT deploy to purely ephemeral container platforms** (such as free-tier stateless dynos without persistent disks) unless persistent volumes are attached—otherwise uploaded files, accounts, conversations, and vectors will be lost on container restart.

## System & Resource Requirements

- **Python:** 3.11+ (CPU execution supported; GPU not required).
- **Model Footprint:**
  - `sentence-transformers/all-MiniLM-L6-v2` (~90 MB download)
  - `cross-encoder/ms-marco-MiniLM-L-6-v2` (~90 MB download when `RERANKER_ENABLED=true`)
- **Memory:** Minimum **2 GB RAM** (4 GB recommended under concurrent users).
- **Disk:** 1.5 GB+ for Python dependencies, Hugging Face model cache, and persistent uploads/vectors.
- **External System Binary (Optional for Scanned PDFs):** Local **Tesseract OCR** (`tesseract-ocr` on Linux, or UB-Mannheim Tesseract installer on Windows 11).

## Docker Deployment (Linux / VPS / Render Persistent Disk)

1. Configure `.env` from `.env.example` on the host (never bake `.env` into the Docker image):
   - Set `APP_ENV=production`
   - Set a strong 32+ character `AUTH_SECRET_KEY`
   - Set `GROQ_API_KEY` and verified `GROQ_MODEL`
   - Set `AUTH_COOKIE_SECURE=true` when serving behind HTTPS
   - Restrict `CORS_ALLOWED_ORIGINS` to your production domain (e.g., `["https://documind.example.com"]`)
2. Build and launch with persistent bind/volume mounts:
   ```powershell
   docker compose up -d --build
   ```
3. Place a TLS-terminating reverse proxy (Nginx, Caddy, or Cloudflare Tunnel / platform LB) in front of port `8000` so HTTPS is enforced and `X-Forwarded-Proto` headers pass cleanly.

## Windows 11 Local Production-Style Run (PowerShell)

```powershell
cd "d:\RAG Model\documind-ai"
.\.venv\Scripts\Activate.ps1
uvicorn app.main:app --host 127.0.0.1 --port 8000 --workers 1
```

## Uvicorn Worker Sizing

Keep `--workers 1` when using local embedded ChromaDB PersistentClient, local SQLite databases, and the in-memory sliding-window rate limiter, so all requests share consistent state without SQLite/Chroma lock contention.
