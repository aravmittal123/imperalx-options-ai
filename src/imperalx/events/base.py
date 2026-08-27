"""Event-detector contract.

An *event* is a scheduled, dated, market-moving occurrence with an importance
score.  Detectors are pluggable: earnings comes from one source, macro releases
from another, and a team can add a third without touching anything downstream.

Detectors never place trades and never score strategies (spec §11).  They answer
exactly one question: *what is coming, when, and how much does it matter?*
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from datetime import datetime

from imperalx.data.schemas import EventData


class EventDetector(ABC):
    """Base class for all event sources."""

    name: str = "abstract"

    @abstractmethod
    def detect(self, symbol: str, asof: datetime, horizon_days: int) -> list[EventData]:
        """Events in ``(asof, asof + horizon_days]``, ascending by timestamp.

        Must return ``[]`` rather than raising when the detector simply has no
        coverage for ``symbol`` — but must raise when it *should* have coverage
        and the lookup failed, so a data outage is never mistaken for calm.
        """

    def health_check(self) -> dict[str, object]:
        return {"detector": self.name, "status": "ok"}

    def __repr__(self) -> str:  # pragma: no cover
        return f"<{type(self).__name__} name={self.name!r}>"


__all__ = ["EventDetector"]
