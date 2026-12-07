"""Pseudonymize identifiers; never persist source names, dates, or filesystem paths."""

import hashlib
import hmac
import secrets
from pathlib import Path


class Privacy:
    def __init__(self, key: bytes):
        if len(key) < 32:
            raise ValueError("Pseudonym key must contain at least 32 bytes")
        self.key = key

    @classmethod
    def local(cls, outputs: Path):
        outputs.mkdir(parents=True, exist_ok=True)
        path = outputs / ".privacy_key"
        if not path.exists():
            with path.open("xb") as stream:
                stream.write(secrets.token_bytes(32))
        return cls(path.read_bytes())

    def token(self, kind: str, value) -> str:
        if value is None or str(value) == "":
            return ""
        digest = hmac.new(self.key, f"{kind}:{value}".encode(), hashlib.sha256).hexdigest()
        return f"{kind}_{digest[:24]}"
