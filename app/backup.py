"""Safe ZIP backup and restore utilities for DocuMind AI persistent storage."""

from __future__ import annotations

import logging
import zipfile
from datetime import datetime, timezone
from pathlib import Path

from app.config import Settings
from app.schemas import BackupActionResponse, BackupInfo, BackupListResponse

logger = logging.getLogger(__name__)


class BackupError(Exception):
    """Raised when backup creation or restore validation fails."""


def _safe_backup_name(backup_name: str) -> str:
    clean = Path(backup_name).name
    if not clean or clean in {".", ".."} or not clean.endswith(".zip"):
        raise BackupError("Invalid backup filename. Expected a '.zip' archive name.")
    return clean


def create_backup(settings: Settings, backup_name: str | None = None) -> BackupInfo:
    """
    Archive persistent uploads, document metadata, SQLite databases, and ChromaDB into backups/.
    """
    settings.ensure_directories()
    timestamp = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
    archive_name = _safe_backup_name(backup_name) if backup_name else f"documind_backup_{timestamp}.zip"
    target_zip = (settings.backup_dir / archive_name).resolve()

    if target_zip.parent != settings.backup_dir.resolve():
        raise BackupError("Resolved backup path escapes backup directory.")

    roots_to_archive = [
        ("uploads", settings.upload_dir),
        ("data/documents", settings.documents_data_dir),
        ("chroma_db", settings.chroma_db_dir),
    ]
    single_files = [
        ("data/chat_history.db", settings.chat_db_path),
        ("data/auth.db", settings.auth_db_path),
    ]

    with zipfile.ZipFile(target_zip, mode="w", compression=zipfile.ZIP_DEFLATED) as zf:
        for arc_prefix, folder in roots_to_archive:
            if not folder.exists():
                continue
            for item in folder.rglob("*"):
                if item.is_file() and item.name != ".gitkeep":
                    rel = item.relative_to(folder).as_posix()
                    zf.write(item, arcname=f"{arc_prefix}/{rel}")

        for arc_name, file_path in single_files:
            if file_path.exists() and file_path.is_file():
                zf.write(file_path, arcname=arc_name)

    stat = target_zip.stat()
    logger.info("Created backup archive '%s' (%d bytes).", archive_name, stat.st_size)
    return BackupInfo(
        backup_name=archive_name,
        size_bytes=stat.st_size,
        created_at=datetime.fromtimestamp(stat.st_mtime, tz=timezone.utc),
    )


def list_backups(settings: Settings) -> BackupListResponse:
    """List available backup archives newest first."""
    settings.ensure_directories()
    items: list[BackupInfo] = []
    for path in settings.backup_dir.glob("*.zip"):
        stat = path.stat()
        items.append(
            BackupInfo(
                backup_name=path.name,
                size_bytes=stat.st_size,
                created_at=datetime.fromtimestamp(stat.st_mtime, tz=timezone.utc),
            )
        )
    items.sort(key=lambda b: b.created_at, reverse=True)
    return BackupListResponse(total_backups=len(items), backups=items)


def restore_backup(backup_name: str, settings: Settings) -> BackupActionResponse:
    """
    Restore persistent storage safely from a backup archive (with Zip-Slip path protection).
    """
    settings.ensure_directories()
    safe_name = _safe_backup_name(backup_name)
    archive_path = (settings.backup_dir / safe_name).resolve()
    if not archive_path.exists() or archive_path.parent != settings.backup_dir.resolve():
        raise BackupError(f"Backup archive '{safe_name}' was not found.")

    target_roots = {
        "uploads": settings.upload_dir.resolve(),
        "data/documents": settings.documents_data_dir.resolve(),
        "chroma_db": settings.chroma_db_dir.resolve(),
    }
    target_files = {
        "data/chat_history.db": settings.chat_db_path.resolve(),
        "data/auth.db": settings.auth_db_path.resolve(),
    }

    restored_count = 0
    with zipfile.ZipFile(archive_path, mode="r") as zf:
        for member in zf.infolist():
            if member.is_dir():
                continue
            member_name = member.filename.replace("\\", "/")
            if member_name.startswith("/") or ".." in member_name.split("/"):
                raise BackupError(f"Unsafe archive entry rejected: '{member.filename}'.")

            dest_path: Path | None = None
            if member_name in target_files:
                dest_path = target_files[member_name]
            else:
                for prefix, root_dir in target_roots.items():
                    if member_name.startswith(prefix + "/"):
                        rel_part = member_name[len(prefix) + 1 :]
                        candidate = (root_dir / rel_part).resolve()
                        if not str(candidate).startswith(str(root_dir)):
                            raise BackupError(f"Unsafe archive path rejected: '{member.filename}'.")
                        dest_path = candidate
                        break

            if dest_path is None:
                continue

            dest_path.parent.mkdir(parents=True, exist_ok=True)
            with zf.open(member, "r") as src, dest_path.open("wb") as dst:
                dst.write(src.read())
            restored_count += 1

    logger.info("Restored %d file(s) from backup '%s'.", restored_count, safe_name)
    return BackupActionResponse(
        message=f"Restored {restored_count} file(s) from '{safe_name}'.",
        backup_name=safe_name,
        restored_files=restored_count,
    )
