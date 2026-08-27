"""A small, honest on-disk cache.

Rationale: option chains are expensive to fetch and rate limits are real, but a
cache that silently serves stale data during a live paper session is a
correctness bug wearing a performance costume.  So:

* every entry records the wall-clock time it was written,
* reads past ``ttl_seconds`` are a **miss**, not a stale hit,
* the cache never swallows a write failure — it logs and degrades to no-cache.
"""

from __future__ import annotations

import hashlib
import json
import pickle
import time
from pathlib import Path
from typing import Any, TypeVar

from imperalx.logging import get_logger

T = TypeVar("T")
log = get_logger("data.cache")


def _key_hash(namespace: str, key: str) -> str:
    digest = hashlib.sha256(f"{namespace}:{key}".encode()).hexdigest()[:24]
    return f"{namespace}_{digest}"


class DiskCache:
    """Namespaced pickle cache with TTLs.

    Pickle is used because option chains are nested Pydantic models; the cache
    directory is local-only and ignored by git, and nothing untrusted is ever
    written into it.
    """

    def __init__(self, directory: str | Path, ttl_seconds: int = 900, enabled: bool = True) -> None:
        self.directory = Path(directory)
        self.ttl_seconds = ttl_seconds
        self.enabled = enabled
        self._hits = 0
        self._misses = 0
        if self.enabled:
            try:
                self.directory.mkdir(parents=True, exist_ok=True)
            except OSError as exc:
                log.warning(
                    "cache disabled: cannot create directory", path=str(directory), error=str(exc)
                )
                self.enabled = False

    # ---- core ----

    def get(self, namespace: str, key: str) -> Any | None:
        if not self.enabled:
            return None
        path = self.directory / f"{_key_hash(namespace, key)}.pkl"
        if not path.exists():
            self._misses += 1
            return None
        try:
            with path.open("rb") as fh:
                payload = pickle.load(fh)
        except (OSError, pickle.UnpicklingError, EOFError, AttributeError) as exc:
            log.warning("cache read failed; treating as miss", key=key, error=str(exc))
            self._misses += 1
            return None

        age = time.time() - float(payload.get("written_at", 0.0))
        if age > self.ttl_seconds:
            self._misses += 1
            log.debug("cache expired", namespace=namespace, key=key, age_s=round(age, 1))
            return None

        self._hits += 1
        return payload.get("value")

    def set(self, namespace: str, key: str, value: Any) -> None:
        if not self.enabled:
            return
        path = self.directory / f"{_key_hash(namespace, key)}.pkl"
        tmp = path.with_suffix(".tmp")
        try:
            with tmp.open("wb") as fh:
                pickle.dump({"written_at": time.time(), "key": key, "value": value}, fh)
            tmp.replace(path)  # atomic
        except (OSError, pickle.PicklingError) as exc:
            log.warning("cache write failed", key=key, error=str(exc))
            tmp.unlink(missing_ok=True)

    def get_or_compute(self, namespace: str, key: str, factory: Any) -> Any:
        cached = self.get(namespace, key)
        if cached is not None:
            return cached
        value = factory()
        self.set(namespace, key, value)
        return value

    # ---- maintenance ----

    def clear(self, namespace: str | None = None) -> int:
        if not self.directory.exists():
            return 0
        pattern = f"{namespace}_*.pkl" if namespace else "*.pkl"
        removed = 0
        for path in self.directory.glob(pattern):
            try:
                path.unlink()
                removed += 1
            except OSError as exc:
                log.warning("cache clear failed for entry", path=str(path), error=str(exc))
        return removed

    def stats(self) -> dict[str, Any]:
        total = self._hits + self._misses
        return {
            "enabled": self.enabled,
            "directory": str(self.directory),
            "ttl_seconds": self.ttl_seconds,
            "hits": self._hits,
            "misses": self._misses,
            "hit_rate": round(self._hits / total, 3) if total else 0.0,
            "entries": len(list(self.directory.glob("*.pkl"))) if self.directory.exists() else 0,
        }


class NullCache(DiskCache):
    """Explicit no-op cache. Used in tests so behaviour is never TTL-dependent."""

    def __init__(self) -> None:  # noqa: D107
        self.directory = Path()
        self.ttl_seconds = 0
        self.enabled = False
        self._hits = 0
        self._misses = 0

    def get(self, namespace: str, key: str) -> Any | None:
        return None

    def set(self, namespace: str, key: str, value: Any) -> None:
        return None


def stable_key(**parts: Any) -> str:
    """Deterministic cache key from keyword parts (order-independent)."""
    return json.dumps(parts, sort_keys=True, default=str)


__all__ = ["DiskCache", "NullCache", "stable_key"]
