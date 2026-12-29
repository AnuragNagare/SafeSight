"""Where snapshots and clips live: a local folder (development, single server) or S3/MinIO."""
from __future__ import annotations

from pathlib import Path
from typing import Iterator, Protocol


class Storage(Protocol):
    def put(self, key: str, data: bytes, content_type: str) -> None: ...
    def get(self, key: str) -> bytes: ...
    def stream(self, key: str, chunk: int = 1 << 16) -> Iterator[bytes]: ...
    def exists(self, key: str) -> bool: ...
    def delete(self, key: str) -> None: ...


def _safe(key: str) -> str:
    parts = [p for p in key.replace("\\", "/").split("/") if p]
    if not parts or any(p in (".", "..") for p in parts):
        raise ValueError(f"bad storage key: {key!r}")
    return "/".join(parts)


class LocalStorage:
    def __init__(self, root: str):
        self.root = Path(root).resolve()
        self.root.mkdir(parents=True, exist_ok=True)

    def _path(self, key: str) -> Path:
        p = (self.root / _safe(key)).resolve()
        if self.root not in p.parents:
            raise ValueError(f"bad storage key: {key!r}")
        return p

    def put(self, key, data, content_type):
        p = self._path(key)
        p.parent.mkdir(parents=True, exist_ok=True)
        tmp = p.with_suffix(p.suffix + ".tmp")
        tmp.write_bytes(data)
        tmp.replace(p)

    def get(self, key):
        return self._path(key).read_bytes()

    def stream(self, key, chunk=1 << 16):
        with open(self._path(key), "rb") as f:
            while b := f.read(chunk):
                yield b

    def exists(self, key):
        return self._path(key).exists()

    def delete(self, key):
        self._path(key).unlink(missing_ok=True)


class S3Storage:
    def __init__(self, bucket: str, endpoint: str | None = None, region: str = "us-east-1"):
        import boto3  # optional: pip install .[s3]
        self.bucket = bucket
        self.s3 = boto3.client("s3", endpoint_url=endpoint, region_name=region)
        try:
            self.s3.head_bucket(Bucket=bucket)
        except Exception:
            self.s3.create_bucket(Bucket=bucket)

    def put(self, key, data, content_type):
        self.s3.put_object(Bucket=self.bucket, Key=_safe(key), Body=data, ContentType=content_type)

    def get(self, key):
        return self.s3.get_object(Bucket=self.bucket, Key=_safe(key))["Body"].read()

    def stream(self, key, chunk=1 << 16):
        body = self.s3.get_object(Bucket=self.bucket, Key=_safe(key))["Body"]
        yield from body.iter_chunks(chunk)

    def exists(self, key):
        try:
            self.s3.head_object(Bucket=self.bucket, Key=_safe(key))
            return True
        except Exception:
            return False

    def delete(self, key):
        self.s3.delete_object(Bucket=self.bucket, Key=_safe(key))


def make_storage(settings) -> Storage:
    if settings.storage == "s3":
        return S3Storage(settings.s3_bucket, settings.s3_endpoint, settings.s3_region)
    return LocalStorage(settings.storage_dir)
