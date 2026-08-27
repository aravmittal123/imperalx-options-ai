"""Regime-classifier contract.

A classifier maps ``(bars, volatility state, event scan)`` to a
:class:`~imperalx.data.schemas.RegimeState`.  Swapping in a different one — an
HMM, a clustering model, a learned classifier — must require no change anywhere
else, which is why the interface is this narrow.

Principle 1 applies here with particular force: regime detection starts
deterministic.  An LLM may later *describe* a regime; it does not get to decide
which bucket a day falls into, because every regime-conditional performance
statistic in the research layer depends on that label being reproducible.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Sequence
from datetime import datetime

from imperalx.data.schemas import Bar, EventRegime, RegimeState, VolatilityState


class RegimeClassifier(ABC):
    """Base class for regime models."""

    name: str = "abstract"

    @abstractmethod
    def classify(
        self,
        symbol: str,
        asof: datetime,
        bars: Sequence[Bar],
        volatility: VolatilityState | None = None,
        event_regime: EventRegime = EventRegime.NORMAL,
    ) -> RegimeState:
        """Return a fully-populated regime state.

        Implementations must set ``features`` and ``rationale`` so a human can
        audit *why* a day was labelled the way it was, and must set
        ``confidence`` honestly — a borderline call should say so.
        """

    def __repr__(self) -> str:  # pragma: no cover
        return f"<{type(self).__name__} name={self.name!r}>"


__all__ = ["RegimeClassifier"]
