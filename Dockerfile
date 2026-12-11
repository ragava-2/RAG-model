# DocuMind AI Production Container Image (CPU-compatible + Local Tesseract OCR)
FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    APP_ENV=production

# Install minimal system dependencies: local Tesseract OCR + healthcheck utility
RUN apt-get update && apt-get install -y --no-install-recommends \
    tesseract-ocr \
    tesseract-ocr-eng \
    libgomp1 \
    curl \
    && rm -rf /var/lib/apt/lists/*

# Create unprivileged runtime user
RUN groupadd --system documind && useradd --system --gid documind --create-home documind

WORKDIR /app

COPY requirements.txt .
RUN pip install --upgrade pip && pip install -r requirements.txt

COPY app ./app
COPY scripts ./scripts

RUN mkdir -p /app/uploads /app/data /app/data/documents /app/data/tmp /app/data/eval_reports /app/chroma_db /app/backups \
    && chown -R documind:documind /app

USER documind

EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=10s --start-period=20s --retries=3 \
    CMD curl -fsS http://127.0.0.1:8000/health || exit 1

# Single Uvicorn worker keeps local ChromaDB, SQLite, and in-memory rate-limiting consistent
CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000", "--workers", "1", "--proxy-headers"]
