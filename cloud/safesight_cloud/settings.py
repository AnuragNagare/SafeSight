"""Settings from environment variables (12-factor), with safe development defaults."""
from __future__ import annotations

import logging
import os
import secrets
from dataclasses import dataclass, field

log = logging.getLogger(__name__)


def _env(name: str, default=None):
    return os.environ.get(f"SAFESIGHT_{name}", default)


@dataclass
class Settings:
    database_url: str = "sqlite:///./safesight.db"
    storage: str = "local"                     # local | s3
    storage_dir: str = "./media"
    s3_bucket: str = "safesight"
    s3_endpoint: str | None = None             # e.g. http://minio:9000
    s3_region: str = "us-east-1"
    secret_key: str = ""
    token_ttl_hours: float = 12.0
    media_url_ttl_s: int = 3600
    retention_days: int = 30
    max_upload_mb: int = 50
    public_url: str = "http://localhost:8000"  # used for links in alerts
    camera_offline_after_s: int = 180
    # alert behaviour
    alert_group_window_s: int = 60
    alert_max_per_camera_hour: int = 6
    alert_max_age_s: int = 600                 # older events (uploaded late) go into one summary
    # channel credentials (routes, i.e. who gets what, are stored per site in the database)
    telegram_bot_token: str | None = None
    whatsapp_token: str | None = None
    whatsapp_phone_id: str | None = None
    whatsapp_template: str | None = None       # approved template name, needed outside the 24 h window
    smtp_host: str | None = None
    smtp_port: int = 587
    smtp_user: str | None = None
    smtp_password: str | None = None
    smtp_from: str = "SafeSight <alerts@localhost>"
    cors_origins: list = field(default_factory=list)

    @classmethod
    def from_env(cls) -> "Settings":
        s = cls()
        for f in s.__dataclass_fields__.values():
            raw = _env(f.name.upper())
            if raw is None:
                continue
            cur = getattr(s, f.name)
            if isinstance(cur, bool):
                val = raw.lower() in ("1", "true", "yes")
            elif isinstance(cur, int):
                val = int(raw)
            elif isinstance(cur, float):
                val = float(raw)
            elif isinstance(cur, list):
                val = [v.strip() for v in raw.split(",") if v.strip()]
            else:
                val = raw
            setattr(s, f.name, val)
        if not s.secret_key:
            s.secret_key = secrets.token_hex(32)
            log.warning("SAFESIGHT_SECRET_KEY not set: using a random key, logins end on restart")
        return s
