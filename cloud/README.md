# SafeSight cloud

Receives events from site computers, sends alerts, and serves the review dashboard.

```
site computer (safesight-edge)                 cloud (safesight-cloud)
  outbox -> uploader ---- HTTPS, API key ---->  API (FastAPI) -> PostgreSQL / SQLite
            heartbeat ------------------------>                -> clips: MinIO / S3 / folder
                                                worker -> alerts: Telegram, WhatsApp, email
                                                       -> clips converted to H.264
                                                       -> old media deleted (retention)
                                                dashboard (React): review, cameras, statistics
```

## Run it on your own computer (no Docker)

```bash
cd cloud
pip install -e ".[dev]"
cd web && npm install && npm run build && cd ..      # the dashboard

set SAFESIGHT_SECRET_KEY=any-long-random-text          # PowerShell: $env:SAFESIGHT_SECRET_KEY="..."
safesight-cloud create-admin --email you@example.com
safesight-cloud create-site --id wh3 --name "Warehouse 3" --route log:me:medium
#   -> prints the site's API key once; copy it

safesight-cloud serve            # http://localhost:8000  (API docs: /api/docs)
safesight-cloud worker           # second terminal: alerts, clip conversion, retention
```

Then point a site at it (in the site config, see `configs/site_demo.yaml`):

```yaml
uploader:
  url: http://localhost:8000
  api_key_env: SAFESIGHT_API_KEY
```

and run `safesight-edge site --config ...` with `SAFESIGHT_API_KEY` set. Or upload an
existing outbox: `safesight-edge upload --outbox outbox --url http://localhost:8000 --key ssk_...`.

The worker needs `ffmpeg` on PATH to make clips play in the browser.

## Production (Docker)

```bash
cp deploy/.env.example deploy/.env           # set every secret
docker compose -f deploy/docker-compose.yml --env-file deploy/.env up -d --build
docker compose -f deploy/docker-compose.yml exec api safesight-cloud create-admin --email you@example.com
```

PostgreSQL, MinIO (clip storage), the API and the worker start together. Put it behind HTTPS
(a reverse proxy such as Caddy or nginx) before connecting real sites.

## Alerts

Routes are per site: who gets which severity on which channel.

```bash
safesight-cloud create-site --id wh3 --name "Warehouse 3" \
    --route telegram:123456789:high --route email:safety@company.com:medium
```

or `PATCH /api/v1/sites/wh3` with `{"alert_routes": [...]}`.

| Channel | Server setting | Recipient (`to`) |
|---|---|---|
| Telegram | `SAFESIGHT_TELEGRAM_BOT_TOKEN` (create a bot with @BotFather) | chat id (send the bot a message, then read it from `getUpdates`) |
| WhatsApp | `SAFESIGHT_WHATSAPP_TOKEN`, `SAFESIGHT_WHATSAPP_PHONE_ID`, `SAFESIGHT_WHATSAPP_TEMPLATE` (Meta WhatsApp Cloud API) | phone number with country code |
| Email | `SAFESIGHT_SMTP_HOST`, `_USER`, `_PASSWORD` | email address |
| log | none | any text; writes to the worker log (testing) |

WhatsApp only allows approved *template* messages to people who have not written to you in
the last 24 hours. Create a template whose body has 4 parameters (what happened, camera,
time, link) and set its name in `SAFESIGHT_WHATSAPP_TEMPLATE`.

How alerts avoid flooding people:

- **Grouping:** the first event of a kind on a camera is sent at once with its snapshot;
  more of the same within 60 s are sent as one summary.
- **Rate limit:** at most 6 alerts per camera per hour. Falls (critical) always go through.
- **Late uploads:** events that reach the cloud more than 10 minutes late (site was offline)
  become one summary message per site, not a burst.
- **Retries:** a failed send is retried up to 3 times; one broken channel does not block others.

## Security

- Site computers authenticate with a per-site API key (only its SHA-256 is stored; rotate with
  `POST /api/v1/sites/{id}/rotate-key`).
- People sign in with email and password (scrypt hashes) and get a 12-hour token. Roles:
  `admin` (sites, users), `reviewer` (review events), `viewer` (read only).
- Snapshots and clips are served through signed links that expire after an hour.
- Uploaded files are checked to really be JPEG / MP4; event ids cannot contain path characters.
- Media is deleted after `SAFESIGHT_RETENTION_DAYS` (default 30); event records stay for statistics.

## Settings

All settings are environment variables starting with `SAFESIGHT_`: see
[`safesight_cloud/settings.py`](safesight_cloud/settings.py) for the full list and defaults.

## Tests

```bash
pytest -q                                                          # SQLite
SAFESIGHT_TEST_DATABASE_URL=postgresql+psycopg://user:pw@localhost/db pytest -q   # PostgreSQL
```
