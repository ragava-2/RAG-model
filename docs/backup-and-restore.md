# Backup, Restore & Recovery (`DocuMind AI`)

## What Gets Backed Up

A DocuMind AI backup archive (`backups/documind_backup_YYYYMMDD_HHMMSS.zip`) captures all persistent runtime state:
- `uploads/` — Original uploaded user documents
- `data/documents/` — Document metadata, SHA-256 hashes, OCR flags, and chunk JSON records
- `data/chat_history.db` — SQLite conversations and messages
- `data/auth.db` — SQLite user accounts and revoked token records
- `chroma_db/` — Persistent ChromaDB HNSW vector store

## Option A: Dashboard / API

1. Open **Settings → Backup & Restore** in the web dashboard and click **Create Backup**.
2. To restore an archive, click **Restore** beside the desired snapshot and confirm.
3. Or invoke via API (`POST /api/backup/create`, `GET /api/backup/list`, `POST /api/backup/restore/{backup_name}`).

## Option B: Windows 11 PowerShell CLI

Create a backup:
```powershell
cd "d:\RAG Model\documind-ai"
.\.venv\Scripts\python.exe scripts\backup_restore.py create
```

List backups:
```powershell
.\.venv\Scripts\python.exe scripts\backup_restore.py list
```

Restore a backup safely (stop the Uvicorn server first when restoring `chroma_db/` or `.db` files in production):
```powershell
.\.venv\Scripts\python.exe scripts\backup_restore.py restore documind_backup_20261211_120000.zip
```

## Safe Re-Indexing & Interrupted Indexing Recovery

- Application startup never deletes user files or vector collections.
- If indexing is interrupted, documents remain safely persisted in `data/documents/` with status `not_indexed` or `failed`. Trigger **Index All Documents** (`POST /api/indexing/all`) to replace any partial vectors for affected documents without duplicating existing records.

## Database Schema Evolution

SQLite stores (`chat_memory.py` and `auth.py`) run non-destructive `CREATE TABLE IF NOT EXISTS` and additive `ALTER TABLE` migrations on startup (`_ensure_columns`) so upgrades preserve existing rows.
