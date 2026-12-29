"""Database tables (SQLAlchemy 2). SQLite for development and tests, PostgreSQL in production."""
from __future__ import annotations

from datetime import datetime, timezone
from typing import Optional

from sqlalchemy import JSON, DateTime, Float, ForeignKey, Index, Integer, String, Text, UniqueConstraint
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column

SEVERITY_ORDER = {"low": 0, "medium": 1, "high": 2, "critical": 3}


def utcnow() -> datetime:
    return datetime.now(timezone.utc)


class Base(DeclarativeBase):
    pass


class Site(Base):
    __tablename__ = "sites"
    id: Mapped[str] = mapped_column(String(64), primary_key=True)
    name: Mapped[str] = mapped_column(String(200))
    api_key_hash: Mapped[str] = mapped_column(String(64), index=True)
    # [{"channel": "telegram", "to": "<chat id>", "min_severity": "high"}, ...]
    alert_routes: Mapped[list] = mapped_column(JSON, default=list)
    timezone: Mapped[str] = mapped_column(String(64), default="Asia/Kolkata")   # for times in alerts
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow)


class Camera(Base):
    __tablename__ = "cameras"
    __table_args__ = (UniqueConstraint("site_id", "camera_id"),)
    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    site_id: Mapped[str] = mapped_column(ForeignKey("sites.id"), index=True)
    camera_id: Mapped[str] = mapped_column(String(64))
    name: Mapped[str] = mapped_column(String(200), default="")
    last_heartbeat: Mapped[Optional[datetime]] = mapped_column(DateTime(timezone=True), nullable=True)
    last_event_at: Mapped[Optional[datetime]] = mapped_column(DateTime(timezone=True), nullable=True)
    health: Mapped[dict] = mapped_column(JSON, default=dict)        # fps, dropped %, error
    # settings edited in the dashboard and pulled by the site computer (zones, rule settings)
    config: Mapped[Optional[dict]] = mapped_column(JSON, nullable=True)
    config_version: Mapped[int] = mapped_column(Integer, default=0, server_default="0")
    config_updated_by: Mapped[Optional[str]] = mapped_column(String(200), nullable=True)
    config_updated_at: Mapped[Optional[datetime]] = mapped_column(DateTime(timezone=True), nullable=True)
    preview_key: Mapped[Optional[str]] = mapped_column(String(300), nullable=True)   # recent blurred frame
    preview_at: Mapped[Optional[datetime]] = mapped_column(DateTime(timezone=True), nullable=True)


class Event(Base):
    __tablename__ = "events"
    __table_args__ = (Index("ix_events_site_time", "site_id", "occurred_at"),)
    id: Mapped[str] = mapped_column(String(64), primary_key=True)  # chosen by the edge: uploads are idempotent
    site_id: Mapped[str] = mapped_column(ForeignKey("sites.id"), index=True)
    camera_id: Mapped[str] = mapped_column(String(64), index=True)
    camera_name: Mapped[str] = mapped_column(String(200), default="")
    rule: Mapped[str] = mapped_column(String(32), index=True)
    label: Mapped[str] = mapped_column(String(100), index=True)
    severity: Mapped[str] = mapped_column(String(16), index=True)
    track_id: Mapped[int] = mapped_column(Integer, default=0)
    occurred_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), index=True)
    received_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow)
    duration_s: Mapped[float] = mapped_column(Float, default=0.0)
    confidence: Mapped[float] = mapped_column(Float, default=0.0)
    box_norm: Mapped[list] = mapped_column(JSON, default=list)
    zone: Mapped[Optional[str]] = mapped_column(String(100), nullable=True)
    model: Mapped[str] = mapped_column(String(200), default="")
    snapshot_key: Mapped[Optional[str]] = mapped_column(String(300), nullable=True)
    clip_key: Mapped[Optional[str]] = mapped_column(String(300), nullable=True)
    frame_key: Mapped[Optional[str]] = mapped_column(String(300), nullable=True)  # blurred frame, no overlays
    media_deleted: Mapped[bool] = mapped_column(default=False)
    review: Mapped[Optional[str]] = mapped_column(String(16), nullable=True, index=True)  # true_alarm | false_alarm
    review_note: Mapped[Optional[str]] = mapped_column(Text, nullable=True)
    reviewed_by: Mapped[Optional[str]] = mapped_column(String(200), nullable=True)
    reviewed_at: Mapped[Optional[datetime]] = mapped_column(DateTime(timezone=True), nullable=True)
    alert_status: Mapped[str] = mapped_column(String(16), default="pending", index=True)
    raw: Mapped[dict] = mapped_column(JSON, default=dict)          # the edge's JSON, as received


class User(Base):
    __tablename__ = "users"
    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    email: Mapped[str] = mapped_column(String(200), unique=True)
    name: Mapped[str] = mapped_column(String(200), default="")
    password_hash: Mapped[str] = mapped_column(String(300))
    role: Mapped[str] = mapped_column(String(16), default="reviewer")  # admin | reviewer | viewer
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow)


class ConfigChange(Base):
    """Every settings change, so a site can see who moved a zone and when."""

    __tablename__ = "config_changes"
    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    site_id: Mapped[str] = mapped_column(String(64), index=True)
    camera_id: Mapped[str] = mapped_column(String(64))
    version: Mapped[int] = mapped_column(Integer)
    config: Mapped[dict] = mapped_column(JSON)
    changed_by: Mapped[str] = mapped_column(String(200))
    changed_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow)


class AlertLog(Base):
    __tablename__ = "alert_log"
    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    site_id: Mapped[str] = mapped_column(String(64), index=True)
    channel: Mapped[str] = mapped_column(String(32))
    to: Mapped[str] = mapped_column(String(200))
    event_ids: Mapped[list] = mapped_column(JSON, default=list)
    group_key: Mapped[str] = mapped_column(String(300), default="", index=True)  # site/camera/label
    text: Mapped[str] = mapped_column(Text, default="")
    status: Mapped[str] = mapped_column(String(16))               # sent | failed
    error: Mapped[Optional[str]] = mapped_column(Text, nullable=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow, index=True)
