"""Uploader behaviour without a cloud: rejection, auth failure, backoff, local cleanup."""
import json
from datetime import datetime, timedelta, timezone

import httpx
import pytest

from safesight_edge.uploader import AuthError, Uploader


def outbox_with(tmp_path, n=1, status="ready"):
    folder = tmp_path / "outbox" / "cam1" / "20261222"
    folder.mkdir(parents=True)
    for i in range(n):
        (folder / f"e{i}.json").write_text(json.dumps({"id": f"e{i}", "status": status, "snapshot": f"e{i}.jpg"}))
        (folder / f"e{i}.jpg").write_bytes(b"\xff\xd8\xff")
    return tmp_path / "outbox", folder


def client(status, body=None):
    return httpx.Client(transport=httpx.MockTransport(lambda r: httpx.Response(status, json=body or {})))


def test_rejected_event_is_not_retried(tmp_path):
    box, folder = outbox_with(tmp_path)
    up = Uploader(box, "http://x", "k", client=client(422, {"detail": "bad"}))
    assert up.run_once() == {"rejected": 1}
    assert (folder / "e0.rejected").exists()
    assert up.run_once() == {}


def test_bad_key_stops_everything(tmp_path):
    box, _ = outbox_with(tmp_path)
    with pytest.raises(AuthError):
        Uploader(box, "http://x", "k", client=client(401)).run_once()


def test_backoff_waits_between_retries(tmp_path):
    box, _ = outbox_with(tmp_path, n=3)
    up = Uploader(box, "http://x", "k", client=client(500))
    assert up.run_once() == {"retry": 1}          # stops after the first failure: cloud is down
    assert up.run_once() == {"waiting": 1, "retry": 1}


def test_cleanup_removes_old_media_only(tmp_path):
    box, folder = outbox_with(tmp_path, n=2)
    old = (datetime.now(timezone.utc) - timedelta(days=10)).isoformat()
    new = datetime.now(timezone.utc).isoformat()
    (folder / "e0.uploaded").write_text(json.dumps({"at": old}))
    (folder / "e1.uploaded").write_text(json.dumps({"at": new}))
    assert Uploader(box, "http://x", "k", keep_days=7).cleanup() == 1
    assert not (folder / "e0.jpg").exists() and (folder / "e0.json").exists()
    assert (folder / "e1.jpg").exists()
