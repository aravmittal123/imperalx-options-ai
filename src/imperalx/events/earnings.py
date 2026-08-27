"""Earnings-event detection.

Two sources, in priority order:

1. A local calendar file (``data/fixtures/earnings.csv``) — the production path
   for a team that maintains its own verified calendar. Columns:
   ``symbol,date,session,confirmed`` where ``session`` is ``bmo``/``amc``.
2. Whatever the data provider knows (the synthetic generator supplies a
   simulated quarterly calendar).

**Importance** is computed, not guessed:  proximity to the event, whether the
date is confirmed, and the underlying's historical earnings-day move.  The LLM
may later *interpret* an event; it never authors this number.
"""

from __future__ import annotations

import csv
from datetime import UTC, date, datetime, time, timedelta
from pathlib import Path

from imperalx.data.base import DataProvider
from imperalx.data.schemas import Bar, EventData, EventType
from imperalx.events.base import EventDetector
from imperalx.logging import get_logger

log = get_logger("events.earnings")

_SESSION_TIME = {"bmo": time(9, 0), "amc": time(16, 15), "unknown": time(16, 0)}


class EarningsDetector(EventDetector):
    """Detects upcoming earnings for a symbol."""

    name = "earnings"

    def __init__(self, provider: DataProvider, calendar_path: Path | None = None) -> None:
        self.provider = provider
        self.calendar_path = calendar_path
        self._calendar: dict[str, list[tuple[date, str, bool]]] | None = None

    # ---- calendar file --------------------------------------------------

    def _load_calendar(self) -> dict[str, list[tuple[date, str, bool]]]:
        if self._calendar is not None:
            return self._calendar
        out: dict[str, list[tuple[date, str, bool]]] = {}
        path = self.calendar_path
        if path and path.exists():
            with path.open("r", encoding="utf-8", newline="") as fh:
                for row in csv.DictReader(fh):
                    try:
                        sym = row["symbol"].strip().upper()
                        d = date.fromisoformat(row["date"].strip())
                    except (KeyError, ValueError) as exc:
                        log.warning("skipping malformed earnings row", row=row, error=str(exc))
                        continue
                    session = (row.get("session") or "unknown").strip().lower()
                    confirmed = str(row.get("confirmed", "")).strip().lower() in {
                        "1",
                        "true",
                        "yes",
                    }
                    out.setdefault(sym, []).append((d, session, confirmed))
            log.info("loaded earnings calendar", symbols=len(out), path=str(path))
        self._calendar = out
        return out

    # ---- detection ------------------------------------------------------

    def detect(self, symbol: str, asof: datetime, horizon_days: int) -> list[EventData]:
        sym = symbol.upper()
        limit = asof.date() + timedelta(days=horizon_days)
        calendar = self._load_calendar().get(sym)

        if calendar:
            events = [
                self._build(sym, d, session, confirmed, asof)
                for d, session, confirmed in sorted(calendar)
                if asof.date() <= d <= limit
            ]
            return [e for e in events if e is not None]

        # Fall back to whatever the provider knows.
        provider_events = self.provider.get_events(sym, asof, horizon_days)
        earnings = [e for e in provider_events if e.event_type is EventType.EARNINGS]
        return [self._rescore(e, asof) for e in earnings]

    def _build(
        self, symbol: str, d: date, session: str, confirmed: bool, asof: datetime
    ) -> EventData | None:
        ts = datetime.combine(d, _SESSION_TIME.get(session, _SESSION_TIME["unknown"]), tzinfo=UTC)
        if ts < asof - timedelta(days=1):
            return None
        return EventData(
            symbol=symbol,
            event_type=EventType.EARNINGS,
            event_timestamp=ts,
            importance=self._importance(symbol, ts, asof, confirmed),
            source="calendar_file",
            description=f"{symbol} earnings ({session})",
            confirmed=confirmed,
        )

    def _rescore(self, event: EventData, asof: datetime) -> EventData:
        return event.model_copy(
            update={
                "importance": self._importance(
                    event.symbol, event.event_timestamp, asof, event.confirmed
                )
            }
        )

    def _importance(self, symbol: str, ts: datetime, asof: datetime, confirmed: bool) -> float:
        """0..1 importance from proximity, confirmation and historical move size."""
        days_out = max(0.0, (ts - asof).total_seconds() / 86400.0)
        proximity = 1.0 - min(1.0, days_out / 30.0)  # 0 at 30d out, 1 on the day
        historical = self._historical_move(symbol, asof)  # typical |move| as a fraction
        magnitude = min(1.0, historical / 0.08) if historical else 0.5
        score = 0.35 + 0.30 * proximity + 0.25 * magnitude + (0.10 if confirmed else 0.0)
        return round(min(1.0, max(0.0, score)), 3)

    def _historical_move(self, symbol: str, asof: datetime) -> float:
        """Crude proxy: the 95th-percentile absolute daily return over a year.

        Deliberately a proxy and labelled as one — without a historical earnings
        calendar we cannot isolate true earnings-day moves, and pretending
        otherwise would put a fabricated number into a decision.
        """
        try:
            bars: list[Bar] = self.provider.get_bars(
                symbol, asof.date() - timedelta(days=380), asof.date()
            )
        except Exception as exc:  # noqa: BLE001 - degraded, and it is reported
            log.debug("historical move proxy unavailable", symbol=symbol, error=str(exc))
            return 0.0
        if len(bars) < 60:
            return 0.0
        rets = sorted(abs(bars[i].close / bars[i - 1].close - 1.0) for i in range(1, len(bars)))
        idx = int(0.95 * (len(rets) - 1))
        return rets[idx]


__all__ = ["EarningsDetector"]
