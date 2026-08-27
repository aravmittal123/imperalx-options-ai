"""Macro-event detection (FOMC, CPI, jobs report).

Macro events are *market-wide*: they apply to every symbol in the universe, so
this detector is symbol-agnostic and keys off the calendar alone.  Importance is
set per event class and then scaled by proximity.

The bundled calendar is a small, explicitly-dated table.  It is illustrative,
not authoritative — a team running this for real should point
``configs/default.yaml`` at a maintained macro calendar file.  Anything past the
table's coverage simply reports no events, which is honest, rather than
extrapolating a schedule.
"""

from __future__ import annotations

import csv
from datetime import UTC, date, datetime, time, timedelta
from pathlib import Path

from imperalx.data.schemas import EventData, EventType
from imperalx.events.base import EventDetector
from imperalx.logging import get_logger

log = get_logger("events.macro")

# Base importance by event class, before proximity scaling.
_BASE_IMPORTANCE = {
    EventType.FED: 0.90,
    EventType.CPI: 0.80,
    EventType.JOBS: 0.70,
    EventType.MACRO: 0.55,
}

_TYPE_ALIASES = {
    "fomc": EventType.FED,
    "fed": EventType.FED,
    "rate_decision": EventType.FED,
    "cpi": EventType.CPI,
    "inflation": EventType.CPI,
    "nfp": EventType.JOBS,
    "jobs": EventType.JOBS,
    "payrolls": EventType.JOBS,
}


class MacroDetector(EventDetector):
    """Reads a macro calendar file; reports nothing when it has no coverage."""

    name = "macro"

    def __init__(
        self, calendar_path: Path | None = None, release_time: time = time(13, 30)
    ) -> None:
        self.calendar_path = calendar_path
        self.release_time = release_time
        self._rows: list[tuple[date, EventType, str]] | None = None

    def _load(self) -> list[tuple[date, EventType, str]]:
        if self._rows is not None:
            return self._rows
        rows: list[tuple[date, EventType, str]] = []
        if self.calendar_path and self.calendar_path.exists():
            with self.calendar_path.open("r", encoding="utf-8", newline="") as fh:
                for row in csv.DictReader(fh):
                    try:
                        d = date.fromisoformat(row["date"].strip())
                    except (KeyError, ValueError) as exc:
                        log.warning("skipping malformed macro row", row=row, error=str(exc))
                        continue
                    raw_type = (row.get("type") or "macro").strip().lower()
                    etype = _TYPE_ALIASES.get(raw_type, EventType.MACRO)
                    rows.append((d, etype, (row.get("description") or raw_type).strip()))
            log.info("loaded macro calendar", rows=len(rows), path=str(self.calendar_path))
        self._rows = sorted(rows)
        return self._rows

    def detect(self, symbol: str, asof: datetime, horizon_days: int) -> list[EventData]:
        limit = asof.date() + timedelta(days=horizon_days)
        out: list[EventData] = []
        for d, etype, description in self._load():
            if not (asof.date() <= d <= limit):
                continue
            ts = datetime.combine(d, self.release_time, tzinfo=UTC)
            days_out = max(0.0, (ts - asof).total_seconds() / 86400.0)
            proximity = 1.0 - min(1.0, days_out / 21.0)
            base = _BASE_IMPORTANCE.get(etype, 0.5)
            importance = round(min(1.0, base * (0.6 + 0.4 * proximity)), 3)
            out.append(
                EventData(
                    symbol=symbol.upper(),
                    event_type=etype,
                    event_timestamp=ts,
                    importance=importance,
                    source="macro_calendar",
                    description=description,
                    confirmed=True,
                )
            )
        return sorted(out, key=lambda e: e.event_timestamp)

    def health_check(self) -> dict[str, object]:
        rows = self._load()
        return {
            "detector": self.name,
            "status": "ok" if rows else "no_calendar",
            "rows": len(rows),
            "coverage_end": str(rows[-1][0]) if rows else None,
            "note": "reports no events beyond the calendar file's coverage",
        }


__all__ = ["MacroDetector"]
