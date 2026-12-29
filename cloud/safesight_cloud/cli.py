"""safesight-cloud {serve, worker, create-admin, create-site}"""
from __future__ import annotations

import argparse
import getpass
import json
import logging
import os

from sqlalchemy import select


def main(argv=None):
    ap = argparse.ArgumentParser(prog="safesight-cloud")
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("serve", help="run the API and dashboard")
    p.add_argument("--host", default="0.0.0.0")
    p.add_argument("--port", type=int, default=8000)
    p = sub.add_parser("worker", help="run alerts, clip conversion and retention")
    p.add_argument("--once", action="store_true")
    p = sub.add_parser("create-admin", help="create the first admin user")
    p.add_argument("--email", required=True)
    p.add_argument("--name", default="Admin")
    p.add_argument("--password", help="default: asked for, or SAFESIGHT_ADMIN_PASSWORD")
    p = sub.add_parser("create-site", help="register a site and print its API key")
    p.add_argument("--id", required=True)
    p.add_argument("--name", required=True)
    p.add_argument("--route", action="append", default=[], metavar="CHANNEL:TO[:MIN_SEVERITY]",
                   help="e.g. telegram:123456789:high (repeatable)")
    p.add_argument("--timezone", default="Asia/Kolkata")
    p = sub.add_parser("export-reviews", help="export reviewed events as a labelling job (YOLO format)")
    p.add_argument("--out", required=True)
    p.add_argument("--days", type=int, default=90)
    p.add_argument("--verdict", choices=["all", "false_alarm", "true_alarm"], default="all")
    p.add_argument("--site")
    a = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")

    from .settings import Settings
    settings = Settings.from_env()
    if a.cmd == "serve":
        import uvicorn

        from .api import create_app
        uvicorn.run(create_app(settings), host=a.host, port=a.port, proxy_headers=True)
        return
    if a.cmd == "worker":
        from .worker import run_worker
        run_worker(settings, once=a.once)
        return

    if a.cmd == "export-reviews":
        from .db import init_db, make_engine, make_sessionmaker
        from .export import export_reviews
        from .storage import make_storage
        engine = make_engine(settings.database_url)
        init_db(engine)
        with make_sessionmaker(engine)() as s:
            print(json.dumps(export_reviews(s, make_storage(settings), a.out, a.days, a.verdict, a.site), indent=2))
        return

    from .db import init_db, make_engine, make_sessionmaker
    from .models import Site, User
    from .security import hash_api_key, hash_password, new_api_key
    engine = make_engine(settings.database_url)
    init_db(engine)
    with make_sessionmaker(engine)() as s:
        if a.cmd == "create-admin":
            pw = a.password or os.environ.get("SAFESIGHT_ADMIN_PASSWORD") or getpass.getpass("password: ")
            if s.scalar(select(User).where(User.email == a.email.lower())):
                raise SystemExit("user exists")
            s.add(User(email=a.email.lower(), name=a.name, password_hash=hash_password(pw), role="admin"))
            s.commit()
            print(f"admin {a.email} created")
        elif a.cmd == "create-site":
            if s.get(Site, a.id):
                raise SystemExit("site exists")
            routes = []
            for r in a.route:
                parts = r.split(":")
                if len(parts) < 2:
                    raise SystemExit(f"bad route {r!r}")
                routes.append({"channel": parts[0], "to": parts[1],
                               "min_severity": parts[2] if len(parts) > 2 else "high"})
            key = new_api_key()
            s.add(Site(id=a.id, name=a.name, api_key_hash=hash_api_key(key), alert_routes=routes,
                       timezone=a.timezone))
            s.commit()
            print(json.dumps({"site": a.id, "api_key": key, "routes": routes}, indent=2))
            print("store the api_key now: it is not shown again")


if __name__ == "__main__":
    main()
