from datetime import datetime, timezone

from sqlalchemy import JSON, Boolean, DateTime, Float, ForeignKey, Integer, String, Text
from sqlalchemy.orm import Mapped, mapped_column

from app.db import Base


def _utc_now() -> datetime:
    return datetime.now(timezone.utc)


class User(Base):
    """Registered user account (SQLite + MySQL 9.4 compatible)."""

    __tablename__ = "users"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    username: Mapped[str] = mapped_column(String(80), unique=True, index=True, nullable=False)
    email: Mapped[str] = mapped_column(String(255), unique=True, index=True, nullable=False)
    password_hash: Mapped[str] = mapped_column(String(255), nullable=False)
    email_notifications: Mapped[bool] = mapped_column(Boolean, default=True, nullable=False)
    research_updates: Mapped[bool] = mapped_column(Boolean, default=False, nullable=False)
    security_alerts: Mapped[bool] = mapped_column(Boolean, default=True, nullable=False)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_utc_now, nullable=False)
    last_login_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)


class AuthSession(Base):
    """Server-side opaque session token store (stores SHA-256 hash only)."""

    __tablename__ = "auth_sessions"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    token_hash: Mapped[str] = mapped_column(String(64), unique=True, index=True, nullable=False)
    user_id: Mapped[int] = mapped_column(Integer, ForeignKey("users.id", ondelete="CASCADE"), index=True, nullable=False)
    expires_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), index=True, nullable=False)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_utc_now, nullable=False)


class PredictionRecord(Base):
    """Stores completed disease risk predictions (SQLite + MySQL 9.4 compatible)."""

    __tablename__ = "predictions"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    disease: Mapped[str] = mapped_column(String(50), index=True, nullable=False)
    disease_display: Mapped[str] = mapped_column(String(80), nullable=False)
    result_label: Mapped[str] = mapped_column(String(100), nullable=False)
    is_positive: Mapped[bool] = mapped_column(Boolean, default=False, nullable=False)
    probability: Mapped[float] = mapped_column(Float, nullable=False)
    model_name: Mapped[str] = mapped_column(String(80), nullable=False, default="xgboost")
    inputs_json: Mapped[dict] = mapped_column(JSON, nullable=False)
    contributions_json: Mapped[list] = mapped_column(JSON, nullable=False, default=list)
    insights_json: Mapped[dict | None] = mapped_column(JSON, nullable=True)
    insights_source: Mapped[str | None] = mapped_column(String(40), nullable=True)
    user_ref: Mapped[str] = mapped_column(String(128), index=True, nullable=False, default="guest")
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_utc_now, index=True, nullable=False)


class UploadedReport(Base):
    """Stores uploaded PDF/TXT/CSV report text previews and extracted metrics."""

    __tablename__ = "uploaded_reports"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    filename: Mapped[str] = mapped_column(String(255), nullable=False)
    file_type: Mapped[str] = mapped_column(String(40), nullable=False)
    extracted_text_preview: Mapped[str] = mapped_column(Text, nullable=False, default="")
    extracted_metrics_json: Mapped[dict] = mapped_column(JSON, nullable=False, default=dict)
    suggested_disease: Mapped[str | None] = mapped_column(String(50), nullable=True)
    user_ref: Mapped[str] = mapped_column(String(128), index=True, nullable=False, default="guest")
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_utc_now, index=True, nullable=False)


class ChatSession(Base):
    """Stores named MediAssist AI chat sessions (SQLite + MySQL 9.4 compatible)."""

    __tablename__ = "chat_sessions"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    session_id: Mapped[str] = mapped_column(String(64), unique=True, index=True, nullable=False)
    title: Mapped[str] = mapped_column(String(120), nullable=False, default="New Chat")
    user_ref: Mapped[str] = mapped_column(String(128), index=True, nullable=False, default="guest")
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_utc_now, nullable=False)
    updated_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_utc_now, index=True, nullable=False)


class ChatMessageRecord(Base):
    """Stores MediAssist AI chat exchanges."""

    __tablename__ = "chat_messages"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    session_id: Mapped[str] = mapped_column(String(64), index=True, nullable=False, default="default")
    role: Mapped[str] = mapped_column(String(20), nullable=False)
    content: Mapped[str] = mapped_column(Text, nullable=False)
    user_ref: Mapped[str] = mapped_column(String(128), index=True, nullable=False, default="guest")
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_utc_now, index=True, nullable=False)
