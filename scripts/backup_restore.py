"""CLI helper for creating, listing, and restoring DocuMind AI backups."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from app.backup import create_backup, list_backups, restore_backup
from app.config import get_settings


def main() -> None:
    parser = argparse.ArgumentParser(description="DocuMind AI Backup & Restore Utility")
    sub = parser.add_subparsers(dest="command", required=True)

    create_cmd = sub.add_parser("create", help="Create a backup ZIP archive")
    create_cmd.add_argument("--name", default=None, help="Optional archive filename (.zip)")

    sub.add_parser("list", help="List available backup archives")

    restore_cmd = sub.add_parser("restore", help="Restore data from a backup ZIP archive")
    restore_cmd.add_argument("name", help="Backup filename inside backups/ directory")

    args = parser.parse_args()
    settings = get_settings()

    if args.command == "create":
        info = create_backup(settings, backup_name=args.name)
        print(f"Created backup: {info.backup_name} ({info.size_bytes} bytes)")
    elif args.command == "list":
        res = list_backups(settings)
        print(f"Total backups: {res.total_backups}")
        for b in res.backups:
            print(f" - {b.backup_name} ({b.size_bytes} bytes, {b.created_at.isoformat()})")
    elif args.command == "restore":
        res = restore_backup(args.name, settings)
        print(res.message)


if __name__ == "__main__":
    main()
