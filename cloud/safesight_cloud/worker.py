"""Background worker: sends alerts, makes clips playable, applies retention. Run one per deployment."""
from __future__ import annotations

import logging
import signal
import time

from .alerts import Dispatcher, channels_from_settings
from .db import init_db, make_engine, make_sessionmaker
from .media import apply_retention, make_clips_playable
from .settings import Settings
from .storage import make_storage

log = logging.getLogger(__name__)


def run_worker(settings: Settings | None = None, interval_s: float = 5.0, once: bool = False):
    settings = settings or Settings.from_env()
    engine = make_engine(settings.database_url)
    init_db(engine)
    Session = make_sessionmaker(engine)
    storage = make_storage(settings)
    dispatcher = Dispatcher(settings, storage, channels_from_settings(settings))
    log.info("worker started: channels %s", sorted(dispatcher.channels))
    stop = False

    def _stop(*_):
        nonlocal stop
        stop = True

    signal.signal(signal.SIGINT, _stop)
    signal.signal(signal.SIGTERM, _stop)
    last_retention = 0.0
    while not stop:
        with Session() as s:
            try:
                stats = dispatcher.run_once(s)
                if stats:
                    log.info("alerts: %s", stats)
                make_clips_playable(s, storage)
                if time.time() - last_retention > 3600:
                    n = apply_retention(s, storage, settings.retention_days)
                    if n:
                        log.info("retention: removed media of %d events", n)
                    last_retention = time.time()
            except Exception:
                log.exception("worker round failed")
                s.rollback()
        if once:
            break
        time.sleep(interval_s)
