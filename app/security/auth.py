"""Argon2id password hashing, HMAC-signed session/bearer tokens, and SQLite user store."""

from __future__ import annotations

import base64
import hashlib
import hmac
import json
import logging
import re
import secrets
import sqlite3
import threading
import time
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional

from argon2 import PasswordHasher
from argon2.exceptions import InvalidHashError, VerificationError, VerifyMismatchError

from app.config import Settings
from app.schemas import UserPublic

logger = logging.getLogger(__name__)

_USERNAME_RE = re.compile(r"^[a-zA-Z0-9_.-]{3,40}$")
_PASSWORD_HASHER = PasswordHasher()

SESSION_COOKIE_NAME = "documind_session"
CSRF_COOKIE_NAME = "documind_csrf"
CSRF_HEADER_NAME = "x-csrf-token"


class AuthError(Exception):
    """Base authentication/authorization failure."""


class UserAlreadyExistsError(AuthError):
    """Raised when registering a username that already exists."""


class InvalidCredentialsError(AuthError):
    """Raised on invalid username/password or expired/revoked token."""


def _b64url_encode(data: bytes) -> str:
    return base64.urlsafe_b64encode(data).rstrip(b"=").decode("ascii")


def _b64url_decode(data: str) -> bytes:
    padding = "=" * (-len(data) % 4)
    return base64.urlsafe_b64decode((data + padding).encode("ascii"))


class AuthStore:
    """SQLite-backed user credential store and token issuer/verifier."""

    def __init__(self, db_path: Path, signing_secret: str, token_ttl_minutes: int = 1440) -> None:
        self.db_path = Path(db_path).resolve()
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._secret = signing_secret.encode("utf-8")
        self.token_ttl_seconds = int(token_ttl_minutes) * 60
        self._lock = threading.Lock()
        self._init_schema()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(str(self.db_path), timeout=15.0)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA foreign_keys = ON;")
        return conn

    def _init_schema(self) -> None:
        with self._lock:
            conn = self._connect()
            try:
                with conn:
                    conn.execute(
                        """
                        CREATE TABLE IF NOT EXISTS users (
                            user_id TEXT PRIMARY KEY,
                            username TEXT NOT NULL UNIQUE COLLATE NOCASE,
                            password_hash TEXT NOT NULL,
                            role TEXT NOT NULL DEFAULT 'user',
                            created_at TEXT NOT NULL
                        )
                        """
                    )
                    conn.execute(
                        """
                        CREATE TABLE IF NOT EXISTS revoked_tokens (
                            jti TEXT PRIMARY KEY,
                            exp INTEGER NOT NULL
                        )
                        """
                    )
            finally:
                conn.close()

    def register_user(self, username: str, password: str, role: str = "user") -> UserPublic:
        """Create a new user with an Argon2id-hashed password."""
        clean_username = (username or "").strip()
        if not _USERNAME_RE.match(clean_username):
            raise ValueError(
                "Username must be 3–40 characters using only letters, digits, '.', '_', or '-'."
            )
        if not isinstance(password, str) or len(password) < 8:
            raise ValueError("Password must be at least 8 characters long.")

        user_id = uuid.uuid4().hex
        now = datetime.now(timezone.utc).isoformat()
        pw_hash = _PASSWORD_HASHER.hash(password)

        with self._lock:
            conn = self._connect()
            try:
                existing = conn.execute(
                    "SELECT 1 FROM users WHERE username = ?",
                    (clean_username,),
                ).fetchone()
                if existing is not None:
                    raise UserAlreadyExistsError(f"Username '{clean_username}' is already registered.")

                with conn:
                    conn.execute(
                        """
                        INSERT INTO users (user_id, username, password_hash, role, created_at)
                        VALUES (?, ?, ?, ?, ?)
                        """,
                        (user_id, clean_username, pw_hash, role, now),
                    )
            finally:
                conn.close()

        logger.info("Registered new user user_id=%s username=%s", user_id, clean_username)
        return UserPublic(
            user_id=user_id,
            username=clean_username,
            role=role,
            created_at=datetime.fromisoformat(now),
        )

    def authenticate_user(self, username: str, password: str) -> UserPublic:
        """Verify username and Argon2id password hash."""
        clean_username = (username or "").strip()
        if not clean_username or not password:
            raise InvalidCredentialsError("Username and password are required.")

        conn = self._connect()
        try:
            row = conn.execute(
                """
                SELECT user_id, username, password_hash, role, created_at
                FROM users
                WHERE username = ?
                """,
                (clean_username,),
            ).fetchone()
        finally:
            conn.close()

        if row is None:
            raise InvalidCredentialsError("Invalid username or password.")

        try:
            _PASSWORD_HASHER.verify(row["password_hash"], password)
        except (VerifyMismatchError, VerificationError, InvalidHashError) as exc:
            raise InvalidCredentialsError("Invalid username or password.") from exc

        return UserPublic(
            user_id=row["user_id"],
            username=row["username"],
            role=row["role"],
            created_at=datetime.fromisoformat(row["created_at"]),
        )

    def get_user_by_id(self, user_id: str) -> Optional[UserPublic]:
        conn = self._connect()
        try:
            row = conn.execute(
                "SELECT user_id, username, role, created_at FROM users WHERE user_id = ?",
                (user_id,),
            ).fetchone()
        finally:
            conn.close()

        if row is None:
            return None
        return UserPublic(
            user_id=row["user_id"],
            username=row["username"],
            role=row["role"],
            created_at=datetime.fromisoformat(row["created_at"]),
        )

    def issue_token(self, user: UserPublic) -> tuple[str, str]:
        """Issue an HMAC-SHA256 signed access token and matching CSRF token."""
        now_ts = int(time.time())
        exp_ts = now_ts + self.token_ttl_seconds
        jti = secrets.token_hex(16)
        csrf_token = secrets.token_hex(16)
        payload = {
            "sub": user.user_id,
            "username": user.username,
            "role": user.role,
            "jti": jti,
            "csrf": csrf_token,
            "iat": now_ts,
            "exp": exp_ts,
        }
        payload_b64 = _b64url_encode(json.dumps(payload, separators=(",", ":")).encode("utf-8"))
        sig = hmac.new(self._secret, payload_b64.encode("ascii"), hashlib.sha256).digest()
        sig_b64 = _b64url_encode(sig)
        return f"{payload_b64}.{sig_b64}", csrf_token

    def verify_token(self, token: str) -> tuple[UserPublic, dict]:
        """Validate signature, expiry, revocation, and user existence."""
        if not token or "." not in token:
            raise InvalidCredentialsError("Malformed authentication token.")

        parts = token.split(".", 1)
        if len(parts) != 2:
            raise InvalidCredentialsError("Malformed authentication token.")

        payload_b64, sig_b64 = parts
        expected_sig = hmac.new(self._secret, payload_b64.encode("ascii"), hashlib.sha256).digest()
        try:
            provided_sig = _b64url_decode(sig_b64)
        except Exception as exc:
            raise InvalidCredentialsError("Malformed authentication signature.") from exc

        if not hmac.compare_digest(expected_sig, provided_sig):
            raise InvalidCredentialsError("Invalid authentication token signature.")

        try:
            payload = json.loads(_b64url_decode(payload_b64).decode("utf-8"))
        except Exception as exc:
            raise InvalidCredentialsError("Unreadable authentication token payload.") from exc

        now_ts = int(time.time())
        if int(payload.get("exp", 0)) < now_ts:
            raise InvalidCredentialsError("Authentication session has expired. Please sign in again.")

        jti = str(payload.get("jti", ""))
        if not jti:
            raise InvalidCredentialsError("Invalid token identifier.")

        conn = self._connect()
        try:
            revoked = conn.execute(
                "SELECT 1 FROM revoked_tokens WHERE jti = ?",
                (jti,),
            ).fetchone()
        finally:
            conn.close()

        if revoked is not None:
            raise InvalidCredentialsError("Authentication session has been logged out.")

        user = self.get_user_by_id(str(payload.get("sub", "")))
        if user is None:
            raise InvalidCredentialsError("User account no longer exists.")

        return user, payload

    def revoke_token(self, token: str) -> None:
        """Invalidate a token on logout."""
        try:
            _, payload = self.verify_token(token)
        except InvalidCredentialsError:
            return

        jti = str(payload.get("jti", ""))
        exp = int(payload.get("exp", int(time.time())))
        if not jti:
            return

        with self._lock:
            conn = self._connect()
            try:
                with conn:
                    conn.execute(
                        "INSERT OR IGNORE INTO revoked_tokens (jti, exp) VALUES (?, ?)",
                        (jti, exp),
                    )
                    conn.execute("DELETE FROM revoked_tokens WHERE exp < ?", (int(time.time()),))
            finally:
                conn.close()


_AUTH_LOCK = threading.Lock()
_AUTH_CACHE: dict[tuple[Path, str], AuthStore] = {}


def get_auth_store(settings: Settings) -> AuthStore:
    """Return a cached AuthStore instance for the configured SQLite path."""
    resolved = settings.auth_db_path.resolve()
    secret = settings.get_signing_secret()
    secret_digest = hashlib.sha256(secret.encode("utf-8")).hexdigest()
    key = (resolved, secret_digest)

    store = _AUTH_CACHE.get(key)
    if store is not None:
        return store

    with _AUTH_LOCK:
        store = _AUTH_CACHE.get(key)
        if store is None:
            store = AuthStore(
                db_path=resolved,
                signing_secret=secret,
                token_ttl_minutes=settings.auth_token_ttl_minutes,
            )
            _AUTH_CACHE[key] = store
        return store
