from __future__ import annotations

import base64
import hashlib
import hmac
import json
import secrets
import sqlite3
import time
from functools import lru_cache
from typing import Literal
from uuid import uuid4

from fastapi import Depends, Header, HTTPException

from app.config import get_settings

Role = Literal["admin", "user"]
TOKEN_TTL_SECONDS = 60 * 60 * 24
PASSWORD_ITERATIONS = 310_000


def _signing_key() -> bytes:
    settings = get_settings()
    secret = settings.admin_token_secret or f"{settings.admin_passcode}:{settings.gemini_api_key[:12]}"
    return hashlib.sha256(secret.encode("utf-8")).digest()


@lru_cache
def _users_db_path() -> str:
    return str(get_settings().resolved_memory_db_path)


def _connect_users() -> sqlite3.Connection:
    conn = sqlite3.connect(_users_db_path())
    conn.row_factory = sqlite3.Row
    conn.execute(
        """
        CREATE TABLE IF NOT EXISTS users (
            id TEXT PRIMARY KEY,
            username TEXT NOT NULL COLLATE NOCASE UNIQUE,
            password_hash TEXT NOT NULL,
            created_at TEXT NOT NULL
        )
        """
    )
    conn.commit()
    return conn


def _password_hash(password: str, salt: bytes | None = None) -> str:
    resolved_salt = salt or secrets.token_bytes(16)
    derived = hashlib.pbkdf2_hmac(
        "sha256", password.encode("utf-8"), resolved_salt, PASSWORD_ITERATIONS
    )
    return f"{resolved_salt.hex()}:{derived.hex()}"


def _verify_password(password: str, stored_hash: str) -> bool:
    try:
        salt_hex, expected_hex = stored_hash.split(":", 1)
        actual = _password_hash(password, bytes.fromhex(salt_hex)).split(":", 1)[1]
        return hmac.compare_digest(actual, expected_hex)
    except (ValueError, TypeError):
        return False


def register_user(username: str, password: str) -> dict[str, str]:
    clean_username = username.strip()
    if not 3 <= len(clean_username) <= 40:
        raise ValueError("Username must be between 3 and 40 characters.")
    if not clean_username.replace("_", "").replace("-", "").isalnum():
        raise ValueError("Username may contain letters, numbers, underscores, and hyphens.")
    if len(password) < 8:
        raise ValueError("Password must be at least 8 characters.")

    now = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    user = {"id": str(uuid4()), "username": clean_username, "created_at": now}
    try:
        with _connect_users() as conn:
            conn.execute(
                "INSERT INTO users (id, username, password_hash, created_at) VALUES (?, ?, ?, ?)",
                (user["id"], user["username"], _password_hash(password), now),
            )
    except sqlite3.IntegrityError as exc:
        raise ValueError("That username is already registered.") from exc
    return user


def authenticate_user(username: str, password: str) -> dict[str, str] | None:
    with _connect_users() as conn:
        row = conn.execute(
            "SELECT id, username, password_hash, created_at FROM users WHERE username = ?",
            (username.strip(),),
        ).fetchone()
    if row is None or not _verify_password(password, row["password_hash"]):
        return None
    return {"id": row["id"], "username": row["username"], "created_at": row["created_at"]}


def list_users() -> list[dict[str, str]]:
    with _connect_users() as conn:
        rows = conn.execute(
            """
            SELECT u.id, u.username, u.created_at,
                   (SELECT COUNT(*) FROM sessions s WHERE s.owner_user_id = u.id) AS sessions,
                   (SELECT COUNT(*) FROM documents d WHERE d.owner_user_id = u.id) AS documents
            FROM users u ORDER BY u.created_at DESC
            """
        ).fetchall()
    return [dict(row) for row in rows]


def _encode_token(payload: dict) -> str:
    raw = json.dumps(payload, separators=(",", ":")).encode("utf-8")
    b64 = base64.urlsafe_b64encode(raw).decode("ascii").rstrip("=")
    sig = hmac.new(_signing_key(), b64.encode("ascii"), hashlib.sha256).hexdigest()
    return f"{b64}.{sig}"


def _decode_token(token: str | None) -> dict | None:
    if not token or "." not in token:
        return None
    try:
        b64, sig = token.split(".", 1)
        expected_sig = hmac.new(_signing_key(), b64.encode("ascii"), hashlib.sha256).hexdigest()
        if not hmac.compare_digest(sig, expected_sig):
            return None
        padded = b64 + "=" * (-len(b64) % 4)
        payload = json.loads(base64.urlsafe_b64decode(padded.encode("ascii")).decode("utf-8"))
        if int(payload.get("exp", 0)) <= int(time.time()):
            return None
        if payload.get("role") not in {"admin", "user"}:
            return None
        return payload
    except (ValueError, TypeError, json.JSONDecodeError):
        return None


def verify_admin_passcode(passcode: str) -> bool:
    expected = get_settings().admin_passcode
    return bool(expected) and secrets.compare_digest(passcode.strip(), expected)


def create_admin_token() -> str:
    return _encode_token({"role": "admin", "exp": int(time.time()) + TOKEN_TTL_SECONDS})


def create_user_token(user: dict[str, str]) -> str:
    return _encode_token(
        {
            "role": "user",
            "sub": user["id"],
            "username": user["username"],
            "exp": int(time.time()) + TOKEN_TTL_SECONDS,
        }
    )


def verify_admin_token(token: str | None) -> bool:
    payload = _decode_token(token)
    return payload is not None and payload.get("role") == "admin"


def resolve_identity(
    authorization: str | None = Header(default=None),
    x_admin_token: str | None = Header(default=None),
) -> dict[str, str]:
    token = x_admin_token
    if not token and authorization and authorization.lower().startswith("bearer "):
        token = authorization[7:].strip()
    payload = _decode_token(token)
    if payload is None:
        return {"role": "user", "user_id": "public", "username": "Guest"}
    return {
        "role": payload["role"],
        "user_id": payload.get("sub", "admin"),
        "username": payload.get("username", "Admin"),
    }


def resolve_role(identity: dict[str, str] = Depends(resolve_identity)) -> Role:
    return "admin" if identity["role"] == "admin" else "user"


def require_admin(role: Role = Depends(resolve_role)) -> Role:
    if role != "admin":
        raise HTTPException(
            status_code=403,
            detail="Admin access required. Sign in as Admin to access backend data.",
        )
    return role


def require_authenticated_user(identity: dict[str, str] = Depends(resolve_identity)) -> dict[str, str]:
    if identity["role"] != "user" or identity["user_id"] == "public":
        raise HTTPException(status_code=401, detail="Sign in to access your account.")
    return identity
