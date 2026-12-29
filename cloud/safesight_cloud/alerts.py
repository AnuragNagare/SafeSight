"""Alerts: who gets told what, and how, without flooding anyone.

Rules, in order, for each new event:
  1. Late uploads (event older than alert_max_age_s, e.g. after a network outage) are not sent
     one by one: each site gets one summary message for them.
  2. Rate limit per camera per hour (critical events, i.e. falls, always go through).
  3. Grouping: the first event of a kind (site + camera + label) is sent at once, with its
     snapshot. More of the same kind within the group window are held and sent as one summary
     when the window ends.
  4. Routing: each site lists routes (channel, recipient, minimum severity).
Failed sends are retried on the next rounds, up to 3 attempts.
"""
from __future__ import annotations

import logging
import smtplib
from collections import defaultdict
from datetime import datetime, timedelta, timezone
from email.message import EmailMessage
from typing import Optional, Protocol
from zoneinfo import ZoneInfo

import httpx
from sqlalchemy import func, select

from .models import SEVERITY_ORDER, AlertLog, Event, Site, utcnow

log = logging.getLogger(__name__)
MAX_ATTEMPTS = 3


def human_label(label: str) -> str:
    if label.startswith("zone_intrusion:"):
        return f"Restricted zone: {label.split(':', 1)[1]}"
    return {"no_helmet": "No helmet", "no_vest": "No safety vest", "fall": "Person down (fall)",
            "unsafe_bend": "Unsafe lifting posture"}.get(label, label.replace("_", " ").capitalize())


def _aware(dt: datetime) -> datetime:
    return dt if dt.tzinfo else dt.replace(tzinfo=timezone.utc)


# ---------------------------------------------------------------- channels
class Channel(Protocol):
    name: str

    def send(self, to: str, text: str, photo: Optional[bytes] = None, params: Optional[list] = None) -> None: ...


class LogChannel:
    """Writes alerts to the log (and keeps them in memory). For development and tests."""

    name = "log"

    def __init__(self):
        self.sent: list[dict] = []

    def send(self, to, text, photo=None, params=None):
        self.sent.append({"to": to, "text": text, "photo": photo is not None, "params": params})
        log.info("ALERT to %s: %s", to, text.replace("\n", " | "))


class TelegramChannel:
    name = "telegram"

    def __init__(self, bot_token: str, client: Optional[httpx.Client] = None):
        self.base = f"https://api.telegram.org/bot{bot_token}"
        self.client = client or httpx.Client(timeout=20)

    def send(self, to, text, photo=None, params=None):
        if photo:
            r = self.client.post(f"{self.base}/sendPhoto", data={"chat_id": to, "caption": text[:1024]},
                                 files={"photo": ("snapshot.jpg", photo, "image/jpeg")})
        else:
            r = self.client.post(f"{self.base}/sendMessage", json={"chat_id": to, "text": text[:4096]})
        body = r.json() if r.headers.get("content-type", "").startswith("application/json") else {}
        if r.status_code != 200 or not body.get("ok"):
            raise RuntimeError(f"telegram {r.status_code}: {body.get('description', r.text[:200])}")


class WhatsAppChannel:
    """WhatsApp Cloud API (Meta). Outside a 24-hour customer window, WhatsApp only allows
    pre-approved template messages, so set SAFESIGHT_WHATSAPP_TEMPLATE to an approved template
    whose body takes 4 parameters: what happened, camera, time, link."""

    name = "whatsapp"

    def __init__(self, token: str, phone_id: str, template: Optional[str] = None,
                 client: Optional[httpx.Client] = None, language: str = "en"):
        self.url = f"https://graph.facebook.com/v21.0/{phone_id}/messages"
        self.headers = {"Authorization": f"Bearer {token}"}
        self.template, self.language = template, language
        self.client = client or httpx.Client(timeout=20)

    def send(self, to, text, photo=None, params=None):
        msg = {"messaging_product": "whatsapp", "to": to.lstrip("+")}
        if self.template and params:
            msg.update({"type": "template", "template": {
                "name": self.template, "language": {"code": self.language},
                "components": [{"type": "body", "parameters": [{"type": "text", "text": str(p)[:200]}
                                                               for p in params]}]}})
        else:
            msg.update({"type": "text", "text": {"body": text[:4096], "preview_url": False}})
        r = self.client.post(self.url, json=msg, headers=self.headers)
        if r.status_code >= 300:
            raise RuntimeError(f"whatsapp {r.status_code}: {r.text[:300]}")


class EmailChannel:
    name = "email"

    def __init__(self, host: str, port: int, user: Optional[str], password: Optional[str], sender: str):
        self.host, self.port, self.user, self.password, self.sender = host, port, user, password, sender

    def send(self, to, text, photo=None, params=None):
        m = EmailMessage()
        m["From"], m["To"] = self.sender, to
        m["Subject"] = "SafeSight: " + text.split("\n", 1)[0]
        m.set_content(text)
        if photo:
            m.add_attachment(photo, maintype="image", subtype="jpeg", filename="snapshot.jpg")
        with smtplib.SMTP(self.host, self.port, timeout=20) as smtp:
            smtp.starttls()
            if self.user:
                smtp.login(self.user, self.password or "")
            smtp.send_message(m)


def channels_from_settings(settings) -> dict[str, Channel]:
    ch: dict[str, Channel] = {"log": LogChannel()}
    if settings.telegram_bot_token:
        ch["telegram"] = TelegramChannel(settings.telegram_bot_token)
    if settings.whatsapp_token and settings.whatsapp_phone_id:
        ch["whatsapp"] = WhatsAppChannel(settings.whatsapp_token, settings.whatsapp_phone_id,
                                         settings.whatsapp_template)
    if settings.smtp_host:
        ch["email"] = EmailChannel(settings.smtp_host, settings.smtp_port, settings.smtp_user,
                                   settings.smtp_password, settings.smtp_from)
    return ch


# ---------------------------------------------------------------- dispatcher
class Dispatcher:
    def __init__(self, settings, storage, channels: dict[str, Channel]):
        self.settings, self.storage, self.channels = settings, storage, channels

    def _link(self, e: Event) -> str:
        return f"{self.settings.public_url.rstrip('/')}/#/events/{e.id}"

    def _local(self, dt: datetime, site: Site) -> str:
        try:
            return _aware(dt).astimezone(ZoneInfo(site.timezone or "UTC")).strftime("%d %b %H:%M:%S")
        except Exception:
            return _aware(dt).strftime("%d %b %H:%M:%S UTC")

    def _deliver(self, s, site: Site, severity: str, text: str, photo, params, event_ids, group_key) -> bool:
        """Send to every route of the site that wants this severity. True if any send worked."""
        routes = [r for r in (site.alert_routes or [])
                  if SEVERITY_ORDER[severity] >= SEVERITY_ORDER.get(r.get("min_severity", "high"), 2)]
        if not routes:
            return True                                # nobody wants this severity: nothing to do
        ok_any = False
        for r in routes:
            ch = self.channels.get(r["channel"])
            if ch is None:
                s.add(AlertLog(site_id=site.id, channel=r["channel"], to=r["to"], event_ids=event_ids,
                               group_key=group_key, text=text, status="failed",
                               error=f"channel '{r['channel']}' not configured on the server"))
                continue
            try:
                ch.send(r["to"], text, photo=photo, params=params)
                s.add(AlertLog(site_id=site.id, channel=r["channel"], to=r["to"], event_ids=event_ids,
                               group_key=group_key, text=text, status="sent"))
                ok_any = True
            except Exception as exc:                    # one bad channel must not block the others
                log.warning("alert via %s failed: %s", r["channel"], exc)
                s.add(AlertLog(site_id=site.id, channel=r["channel"], to=r["to"], event_ids=event_ids,
                               group_key=group_key, text=text, status="failed", error=str(exc)[:500]))
        return ok_any

    def _bump_attempt(self, e: Event):
        raw = dict(e.raw or {})
        raw["_alert_attempts"] = raw.get("_alert_attempts", 0) + 1
        e.raw = raw
        if raw["_alert_attempts"] >= MAX_ATTEMPTS:
            e.alert_status = "failed"

    def run_once(self, s, now: Optional[datetime] = None) -> dict:
        now = now or utcnow()
        st = self.settings
        stats = defaultdict(int)
        sites = {x.id: x for x in s.scalars(select(Site))}
        pending = list(s.scalars(select(Event).where(Event.alert_status == "pending").order_by(Event.occurred_at)))

        late = defaultdict(list)
        for e in pending:
            site = sites[e.site_id]
            if not site.alert_routes:
                e.alert_status = "no_route"
                stats["no_route"] += 1
                continue
            if (now - _aware(e.occurred_at)).total_seconds() > st.alert_max_age_s:
                late[site.id].append(e)
                continue
            key = f"{e.site_id}/{e.camera_id}/{e.label}"
            hour_ago = now - timedelta(hours=1)
            sent_hour = s.scalar(select(func.count(AlertLog.id)).where(
                AlertLog.site_id == e.site_id, AlertLog.status == "sent", AlertLog.created_at >= hour_ago,
                AlertLog.group_key.like(f"{e.site_id}/{e.camera_id}/%")))
            if sent_hour >= st.alert_max_per_camera_hour and e.severity != "critical":
                e.alert_status = "suppressed"
                stats["suppressed"] += 1
                continue
            last = s.scalar(select(func.max(AlertLog.created_at)).where(
                AlertLog.group_key == key, AlertLog.status == "sent"))
            if last and (now - _aware(last)).total_seconds() < st.alert_group_window_s:
                e.alert_status = "grouped"              # summarised when the window closes
                stats["grouped"] += 1
                continue
            photo = None
            if e.snapshot_key and self.storage.exists(e.snapshot_key):
                photo = self.storage.get(e.snapshot_key)
            when = self._local(e.occurred_at, site)
            what = human_label(e.label)
            cam = e.camera_name or e.camera_id
            text = (f"[{e.severity.upper()}] {what}\n{cam} - {site.name}\n{when} - confidence {e.confidence:.2f}\n"
                    f"Review: {self._link(e)}")
            if self._deliver(s, site, e.severity, text, photo, [what, cam, when, self._link(e)], [e.id], key):
                e.alert_status = "sent"
                stats["sent"] += 1
            else:
                self._bump_attempt(e)
                stats["failed_attempt"] += 1
            s.flush()

        # summaries for groups whose window has closed
        grouped = list(s.scalars(select(Event).where(Event.alert_status == "grouped")))
        by_key = defaultdict(list)
        for e in grouped:
            by_key[f"{e.site_id}/{e.camera_id}/{e.label}"].append(e)
        for key, evs in by_key.items():
            last = s.scalar(select(func.max(AlertLog.created_at)).where(
                AlertLog.group_key == key, AlertLog.status == "sent"))
            if last and (now - _aware(last)).total_seconds() < st.alert_group_window_s:
                continue
            site = sites[evs[0].site_id]
            sev = max((e.severity for e in evs), key=lambda v: SEVERITY_ORDER[v])
            cam = evs[0].camera_name or evs[0].camera_id
            text = (f"[{sev.upper()}] {len(evs)} more: {human_label(evs[0].label)}\n{cam} - {site.name}\n"
                    f"{self._local(evs[0].occurred_at, site)} to {self._local(evs[-1].occurred_at, site)}\n"
                    f"Review: {self.settings.public_url.rstrip('/')}/#/events?camera={evs[0].camera_id}")
            ok = self._deliver(s, site, sev, text, None, None, [e.id for e in evs], key)
            for e in evs:
                e.alert_status = "sent" if ok else "grouped"
            stats["group_summaries"] += 1

        # one message per site for late uploads
        for site_id, evs in late.items():
            site = sites[site_id]
            sev = max((e.severity for e in evs), key=lambda v: SEVERITY_ORDER[v])
            labels = defaultdict(int)
            for e in evs:
                labels[human_label(e.label)] += 1
            lines = ", ".join(f"{n} x {lb}" for lb, n in sorted(labels.items()))
            text = (f"[LATE] {len(evs)} events uploaded late from {site.name} (site was offline?)\n{lines}\n"
                    f"Review: {self.settings.public_url.rstrip('/')}/#/events")
            ok = self._deliver(s, site, sev, text, None, None, [e.id for e in evs], f"{site_id}/_late")
            for e in evs:
                if ok:
                    e.alert_status = "late_sent"
                else:
                    self._bump_attempt(e)
            stats["late_summaries"] += 1
        s.commit()
        return dict(stats)
