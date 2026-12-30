"""Self-contained password hashing (stdlib scrypt) and DB-backed session management."""

from __future__ import annotations

import base64
import hashlib
import hmac
import secrets
from datetime import datetime, timedelta, timezone

from fastapi import Response
from sqlalchemy import delete, select
from sqlalchemy.orm import Session

from app.config import Settings
from app.models import AuthSession, User

SCRYPT_N = 2**14
SCRYPT_R = 8
SCRYPT_P = 1
SCRYPT_DKLEN = 32
SESSION_DEFAULT_SECONDS = 60 * 60 * 24  # 1 day
SESSION_REMEMBER_SECONDS = 60 * 60 * 24 * 30  # 30 days


def hash_password(password: str) -> str:
    salt = secrets.token_bytes(16)
    digest = hashlib.scrypt(
        password.encode("utf-8"),
        salt=salt,
        n=SCRYPT_N,
        r=SCRYPT_R,
        p=SCRYPT_P,
        dklen=SCRYPT_DKLEN,
    )
    salt_b64 = base64.b64encode(salt).decode("ascii")
    hash_b64 = base64.b64encode(digest).decode("ascii")
    return f"scrypt${SCRYPT_N}${SCRYPT_R}${SCRYPT_P}${salt_b64}${hash_b64}"


def verify_password(password: str, stored_hash: str) -> bool:
    try:
        scheme, n_str, r_str, p_str, salt_b64, expected_b64 = stored_hash.split("$", 5)
        if scheme != "scrypt":
            return False
        salt = base64.b64decode(salt_b64.encode("ascii"))
        expected = base64.b64decode(expected_b64.encode("ascii"))
        actual = hashlib.scrypt(
            password.encode("utf-8"),
            salt=salt,
            n=int(n_str),
            r=int(r_str),
            p=int(p_str),
            dklen=len(expected),
        )
        return hmac.compare_digest(actual, expected)
    except Exception:
        return False


def _hash_token(raw_token: str) -> str:
    return hashlib.sha256(raw_token.encode("utf-8")).hexdigest()


def _as_utc(dt: datetime) -> datetime:
    if dt.tzinfo is None:
        return dt.replace(tzinfo=timezone.utc)
    return dt.astimezone(timezone.utc)


def create_session(db: Session, user: User, *, remember_me: bool = False) -> tuple[str, int]:
    raw_token = secrets.token_urlsafe(32)
    max_age = SESSION_REMEMBER_SECONDS if remember_me else SESSION_DEFAULT_SECONDS
    expires_at = datetime.now(timezone.utc) + timedelta(seconds=max_age)
    db.add(AuthSession(token_hash=_hash_token(raw_token), user_id=user.id, expires_at=expires_at))
    db.commit()
    return raw_token, max_age


def get_user_by_session_token(db: Session, raw_token: str | None) -> User | None:
    if not raw_token:
        return None
    token_hash = _hash_token(raw_token)
    session_row = db.scalar(select(AuthSession).where(AuthSession.token_hash == token_hash))
    if session_row is None:
        return None
    if _as_utc(session_row.expires_at) <= datetime.now(timezone.utc):
        db.delete(session_row)
        db.commit()
        return None
    return db.get(User, session_row.user_id)


def revoke_session(db: Session, raw_token: str | None) -> None:
    if not raw_token:
        return
    token_hash = _hash_token(raw_token)
    db.execute(delete(AuthSession).where(AuthSession.token_hash == token_hash))
    db.commit()


def revoke_other_sessions(db: Session, user_id: int, current_raw_token: str | None) -> None:
    stmt = delete(AuthSession).where(AuthSession.user_id == user_id)
    if current_raw_token:
        stmt = stmt.where(AuthSession.token_hash != _hash_token(current_raw_token))
    db.execute(stmt)
    db.commit()


def set_session_cookie(response: Response, settings: Settings, raw_token: str, max_age: int) -> None:
    response.set_cookie(
        key=settings.session_cookie_name,
        value=raw_token,
        max_age=max_age,
        httponly=True,
        samesite="lax",
        secure=settings.cookie_secure,
        path="/",
    )


def clear_session_cookie(response: Response, settings: Settings) -> None:
    response.delete_cookie(
        key=settings.session_cookie_name,
        path="/",
        httponly=True,
        samesite="lax",
    )


def serialize_user(user: User) -> dict:
    return {
        "id": user.id,
        "username": user.username,
        "email": user.email,
        "preferences": {
            "emailNotifications": user.email_notifications,
            "researchUpdates": user.research_updates,
            "securityAlerts": user.security_alerts,
        },
        "created_at": user.created_at.isoformat() if user.created_at else None,
        "last_login_at": user.last_login_at.isoformat() if user.last_login_at else None,
    }
