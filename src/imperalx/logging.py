"""Structured logging and the append-only decision audit log.

Two separate concerns live here:

``get_logger``
    Ordinary application logging (console or JSON), with secret redaction.

``AuditLog``
    An append-only JSONL record of every *decision* the system makes.  This is
    what proves — to a teammate, to a judge, or to future-you — that a trade was
    reached through the documented pipeline and that the risk engine was
    consulted.  Audit entries are never overwritten or deleted.
"""

from __future__ import annotations

import json
import logging
import os
import sys
import threading
import uuid
from collections.abc import Mapping
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

_DEFAULT_REDACT = ("api_key", "secret_key", "secret", "token", "password", "authorization")
_configured = False
_lock = threading.Lock()


# ---------------------------------------------------------------------------
# Redaction
# ---------------------------------------------------------------------------


def redact(payload: Any, redact_keys: tuple[str, ...] = _DEFAULT_REDACT) -> Any:
    """Recursively mask values whose key looks like a secret."""
    if isinstance(payload, Mapping):
        return {
            k: (
                "<redacted>"
                if any(r in str(k).lower() for r in redact_keys)
                else redact(v, redact_keys)
            )
            for k, v in payload.items()
        }
    if isinstance(payload, (list, tuple)):
        return [redact(v, redact_keys) for v in payload]
    return payload


class _JsonFormatter(logging.Formatter):
    def format(self, record: logging.LogRecord) -> str:
        base: dict[str, Any] = {
            "ts": datetime.fromtimestamp(record.created, tz=UTC).isoformat(),
            "level": record.levelname,
            "logger": record.name,
            "message": record.getMessage(),
        }
        extra = getattr(record, "extra_fields", None)
        if extra:
            base["fields"] = redact(extra)
        if record.exc_info:
            base["exception"] = self.formatException(record.exc_info)
        return json.dumps(base, default=str)


class _ConsoleFormatter(logging.Formatter):
    _COLORS = {
        "DEBUG": "\033[38;5;244m",
        "INFO": "\033[38;5;39m",
        "WARNING": "\033[38;5;214m",
        "ERROR": "\033[38;5;196m",
        "CRITICAL": "\033[48;5;196;38;5;231m",
    }
    _RESET = "\033[0m"

    def __init__(self, use_color: bool = True) -> None:
        super().__init__()
        self.use_color = use_color and sys.stderr.isatty()

    def format(self, record: logging.LogRecord) -> str:
        ts = datetime.fromtimestamp(record.created, tz=UTC).strftime("%H:%M:%S")
        level = record.levelname
        if self.use_color:
            level = f"{self._COLORS.get(level, '')}{level:<8}{self._RESET}"
        else:
            level = f"{level:<8}"
        name = record.name.replace("imperalx.", "")
        line = f"{ts} {level} {name:<28} {record.getMessage()}"
        extra = getattr(record, "extra_fields", None)
        if extra:
            safe = redact(extra)
            line += "  " + " ".join(f"{k}={v}" for k, v in safe.items())
        if record.exc_info:
            line += "\n" + self.formatException(record.exc_info)
        return line


def configure_logging(
    level: str = "INFO",
    fmt: str = "console",
    *,
    force: bool = False,
) -> None:
    """Install the root handler. Idempotent unless ``force`` is set."""
    global _configured
    with _lock:
        if _configured and not force:
            return
        root = logging.getLogger("imperalx")
        for handler in list(root.handlers):
            root.removeHandler(handler)
        handler = logging.StreamHandler(stream=sys.stderr)
        handler.setFormatter(_JsonFormatter() if fmt == "json" else _ConsoleFormatter())
        root.addHandler(handler)
        root.setLevel(getattr(logging, level.upper(), logging.INFO))
        root.propagate = False
        _configured = True


class _BoundLogger:
    """Thin adapter that lets callers pass structured fields as kwargs."""

    def __init__(self, logger: logging.Logger, bound: dict[str, Any] | None = None) -> None:
        self._logger = logger
        self._bound = bound or {}

    def bind(self, **fields: Any) -> _BoundLogger:
        return _BoundLogger(self._logger, {**self._bound, **fields})

    def _log(self, level: int, msg: str, exc_info: bool = False, **fields: Any) -> None:
        merged = {**self._bound, **fields}
        self._logger.log(level, msg, exc_info=exc_info, extra={"extra_fields": merged})

    def debug(self, msg: str, **f: Any) -> None:
        self._log(logging.DEBUG, msg, **f)

    def info(self, msg: str, **f: Any) -> None:
        self._log(logging.INFO, msg, **f)

    def warning(self, msg: str, **f: Any) -> None:
        self._log(logging.WARNING, msg, **f)

    def error(self, msg: str, *, exc_info: bool = False, **f: Any) -> None:
        self._log(logging.ERROR, msg, exc_info=exc_info, **f)

    def exception(self, msg: str, **f: Any) -> None:
        self._log(logging.ERROR, msg, exc_info=True, **f)

    def critical(self, msg: str, **f: Any) -> None:
        self._log(logging.CRITICAL, msg, **f)


def get_logger(name: str, **bound: Any) -> _BoundLogger:
    if not _configured:
        configure_logging(
            os.environ.get("LOG_LEVEL", "INFO"), os.environ.get("LOG_FORMAT", "console")
        )
    full = name if name.startswith("imperalx") else f"imperalx.{name}"
    return _BoundLogger(logging.getLogger(full), bound)


# ---------------------------------------------------------------------------
# Audit log  (spec §33)
# ---------------------------------------------------------------------------


class AuditLog:
    """Append-only JSONL decision log.

    Every entry carries a ``run_id`` so one pipeline execution can be replayed
    end to end, and a monotonically increasing ``seq`` within that run.
    """

    def __init__(self, path: str | Path, run_id: str | None = None) -> None:
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.run_id = run_id or uuid.uuid4().hex[:12]
        self._seq = 0
        self._lock = threading.Lock()
        self._log = get_logger("audit")
        self._memory: list[dict[str, Any]] = []

    def record(self, stage: str, /, **fields: Any) -> dict[str, Any]:
        """Write one audit entry and return it.

        ``stage`` is positional-only so that a payload containing its own
        ``stage`` key cannot collide with the parameter — audit payloads come
        from many callers and a name clash there would be a runtime TypeError in
        the middle of a trading decision.
        """
        with self._lock:
            self._seq += 1
            entry: dict[str, Any] = {
                "run_id": self.run_id,
                "seq": self._seq,
                "timestamp": datetime.now(tz=UTC).isoformat(),
                "stage": stage,
                **redact(fields),
            }
            self._memory.append(entry)
            try:
                with self.path.open("a", encoding="utf-8") as fh:
                    fh.write(json.dumps(entry, default=str) + "\n")
            except OSError as exc:
                # Audit is important but must never take the process down mid-trade.
                self._log.error("audit write failed", path=str(self.path), error=str(exc))
        return entry

    @property
    def entries(self) -> list[dict[str, Any]]:
        """In-memory view of entries written by *this* instance."""
        return list(self._memory)

    def read_all(self) -> list[dict[str, Any]]:
        """Read every entry ever written to the file."""
        if not self.path.exists():
            return []
        out: list[dict[str, Any]] = []
        with self.path.open("r", encoding="utf-8") as fh:
            for line_no, line in enumerate(fh, 1):
                line = line.strip()
                if not line:
                    continue
                try:
                    out.append(json.loads(line))
                except json.JSONDecodeError:
                    self._log.warning("skipping malformed audit line", line_no=line_no)
        return out


class NullAuditLog(AuditLog):
    """No-op audit log for unit tests and dry runs."""

    def __init__(self) -> None:  # noqa: D107
        self.run_id = "null"
        self._seq = 0
        self._lock = threading.Lock()
        self._log = get_logger("audit.null")
        self._memory = []
        self.path = Path(os.devnull)

    def record(self, stage: str, /, **fields: Any) -> dict[str, Any]:
        with self._lock:
            self._seq += 1
            entry = {"run_id": self.run_id, "seq": self._seq, "stage": stage, **fields}
            self._memory.append(entry)
        return entry


__all__ = ["AuditLog", "NullAuditLog", "configure_logging", "get_logger", "redact"]
