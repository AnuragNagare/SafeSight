"""Passwords, login tokens, site API keys and signed media links. Standard library only."""
from __future__ import annotations

import base64
import hashlib
import hmac
import json
import secrets
import time

SCRYPT = {"n": 2 ** 14, "r": 8, "p": 1}


def _b64(b: bytes) -> str:
    return base64.urlsafe_b64encode(b).rstrip(b"=").decode()


def _unb64(s: str) -> bytes:
    return base64.urlsafe_b64decode(s + "=" * (-len(s) % 4))


def hash_password(password: str) -> str:
    if len(password) < 8:
        raise ValueError("password must be at least 8 characters")
    salt = secrets.token_bytes(16)
    h = hashlib.scrypt(password.encode(), salt=salt, dklen=32, **SCRYPT)
    return f"scrypt${SCRYPT['n']}${SCRYPT['r']}${SCRYPT['p']}${_b64(salt)}${_b64(h)}"


def verify_password(password: str, stored: str) -> bool:
    try:
        _, n, r, p, salt, h = stored.split("$")
        got = hashlib.scrypt(password.encode(), salt=_unb64(salt), dklen=32, n=int(n), r=int(r), p=int(p))
        return hmac.compare_digest(got, _unb64(h))
    except (ValueError, TypeError):
        return False


def make_token(secret: str, user_id: int, ttl_s: float) -> str:
    body = _b64(json.dumps({"uid": user_id, "exp": int(time.time() + ttl_s)}).encode())
    sig = _b64(hmac.new(secret.encode(), body.encode(), hashlib.sha256).digest())
    return f"{body}.{sig}"


def read_token(secret: str, token: str) -> int | None:
    """User id from a valid, unexpired token, else None."""
    try:
        body, sig = token.split(".")
        want = _b64(hmac.new(secret.encode(), body.encode(), hashlib.sha256).digest())
        if not hmac.compare_digest(sig, want):
            return None
        data = json.loads(_unb64(body))
        return int(data["uid"]) if data["exp"] > time.time() else None
    except (ValueError, KeyError, TypeError):
        return None


def new_api_key() -> str:
    return "ssk_" + secrets.token_urlsafe(32)


def hash_api_key(key: str) -> str:
    return hashlib.sha256(key.encode()).hexdigest()


def sign_media(secret: str, key: str, ttl_s: int) -> str:
    """Query string for a time-limited media link (<video src> cannot send auth headers)."""
    exp = int(time.time() + ttl_s)
    sig = _b64(hmac.new(secret.encode(), f"media:{key}:{exp}".encode(), hashlib.sha256).digest())
    return f"exp={exp}&sig={sig}"


def check_media(secret: str, key: str, exp: int, sig: str) -> bool:
    if exp < time.time():
        return False
    want = _b64(hmac.new(secret.encode(), f"media:{key}:{exp}".encode(), hashlib.sha256).digest())
    return hmac.compare_digest(sig, want)
