"""Composite event detector — the single entry point the Event Agent calls.

Fans out to every enabled detector, merges the results, de-duplicates events
that two sources both report, and returns them ranked by importance.

Failure policy (spec §34): a detector that raises does **not** silently vanish
from the result.  Its failure is recorded in :attr:`EventScan.failures`, and the
caller can decide whether a partial scan is good enough.  Trading on "no events
found" when the earnings feed was down is exactly the kind of quiet wrongness
this project is built to avoid.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timedelta
from pathlib import Path

from imperalx.config import AppConfig
from imperalx.data.base import DataProvider
from imperalx.data.schemas import EventData, EventRegime
from imperalx.errors import ImperalXError
from imperalx.events.base import EventDetector
from imperalx.events.earnings import EarningsDetector
from imperalx.events.macro import MacroDetector
from imperalx.logging import get_logger

log = get_logger("events.detector")


@dataclass(slots=True)
class EventScan:
    """Result of one scan. Carries partial-failure information explicitly."""

    symbol: str
    asof: datetime
    events: list[EventData] = field(default_factory=list)
    failures: dict[str, str] = field(default_factory=dict)
    detectors_run: list[str] = field(default_factory=list)

    @property
    def is_complete(self) -> bool:
        """True only when every enabled detector answered."""
        return not self.failures

    @property
    def primary(self) -> EventData | None:
        """Most important event, tie-broken by soonest."""
        if not self.events:
            return None
        return sorted(self.events, key=lambda e: (-e.importance, e.event_timestamp))[0]

    def regime(self, asof: datetime, days_before: int, days_after: int) -> EventRegime:
        for e in self.events:
            if e.is_active(asof, days_before, days_after):
                return EventRegime.EVENT_ACTIVE
        return EventRegime.NORMAL

    def to_dict(self) -> dict[str, object]:
        return {
            "symbol": self.symbol,
            "asof": self.asof.isoformat(),
            "detectors_run": self.detectors_run,
            "complete": self.is_complete,
            "failures": self.failures,
            "events": [
                {
                    "symbol": e.symbol,
                    "event_type": str(e.event_type),
                    "event_timestamp": e.event_timestamp.isoformat(),
                    "importance": e.importance,
                    "source": e.source,
                    "confirmed": e.confirmed,
                }
                for e in self.events
            ],
        }


class CompositeEventDetector:
    """Runs every configured detector and merges their output."""

    def __init__(self, config: AppConfig, detectors: list[EventDetector]) -> None:
        self.config = config
        self.detectors = detectors

    @classmethod
    def from_config(cls, config: AppConfig, provider: DataProvider) -> CompositeEventDetector:
        fixtures = config.runtime.data_dir / "fixtures"
        available: dict[str, EventDetector] = {
            "earnings": EarningsDetector(provider, fixtures / "earnings.csv"),
            "macro": MacroDetector(fixtures / "macro_calendar.csv"),
        }
        chosen: list[EventDetector] = []
        for name in config.events.enabled_detectors:
            detector = available.get(name)
            if detector is None:
                log.warning("unknown event detector requested; skipping", detector=name)
                continue
            chosen.append(detector)
        return cls(config, chosen)

    # ---- scanning -------------------------------------------------------

    def scan(self, symbol: str, asof: datetime, horizon_days: int | None = None) -> EventScan:
        horizon = horizon_days or (self.config.events.window_days_before + 7)
        scan = EventScan(symbol=symbol.upper(), asof=asof)
        collected: list[EventData] = []

        for detector in self.detectors:
            scan.detectors_run.append(detector.name)
            try:
                found = detector.detect(symbol, asof, horizon)
            except ImperalXError as exc:
                scan.failures[detector.name] = str(exc)
                log.error(
                    "event detector failed", detector=detector.name, symbol=symbol, error=str(exc)
                )
                continue
            except Exception as exc:  # noqa: BLE001 - recorded, never swallowed
                scan.failures[detector.name] = f"{type(exc).__name__}: {exc}"
                log.exception(
                    "event detector raised unexpectedly", detector=detector.name, symbol=symbol
                )
                continue
            collected.extend(found)

        threshold = self.config.events.min_importance
        deduped = _dedupe(collected)
        scan.events = sorted(
            (e for e in deduped if e.importance >= threshold),
            key=lambda e: (-e.importance, e.event_timestamp),
        )
        log.debug(
            "event scan complete",
            symbol=symbol,
            found=len(scan.events),
            failures=len(scan.failures),
        )
        return scan

    def health_check(self) -> list[dict[str, object]]:
        return [d.health_check() for d in self.detectors]


def _dedupe(events: list[EventData]) -> list[EventData]:
    """Collapse events that two sources both reported.

    Same symbol + same type within 24 hours is treated as one event; the version
    with the higher importance wins, and a confirmed date beats an estimated one.
    """
    out: list[EventData] = []
    for event in sorted(events, key=lambda e: e.event_timestamp):
        match = None
        for existing in out:
            same = (
                existing.symbol == event.symbol
                and existing.event_type is event.event_type
                and abs(existing.event_timestamp - event.event_timestamp) <= timedelta(hours=24)
            )
            if same:
                match = existing
                break
        if match is None:
            out.append(event)
            continue
        better = (event.confirmed and not match.confirmed) or (
            event.confirmed == match.confirmed and event.importance > match.importance
        )
        if better:
            out[out.index(match)] = event
    return out


def default_calendar_paths(config: AppConfig) -> dict[str, Path]:
    fixtures = config.runtime.data_dir / "fixtures"
    return {"earnings": fixtures / "earnings.csv", "macro": fixtures / "macro_calendar.csv"}


__all__ = ["CompositeEventDetector", "EventScan", "default_calendar_paths"]
