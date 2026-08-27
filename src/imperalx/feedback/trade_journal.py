"""The trade journal (spec §46).

Records, for every closed trade, what the system *predicted* alongside what
actually *happened*.  That pairing is the entire point: total P&L tells you
whether you made money, and the journal tells you whether you made it for the
reason you thought you would.

The distinction matters because a strategy that is right by accident will keep
being traded and will eventually stop working, and nothing in a P&L curve
distinguishes it from one that is right on purpose.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from imperalx.data.feature_store import FeatureStore
from imperalx.logging import get_logger
from imperalx.portfolio.pnl import attribute
from imperalx.portfolio.positions import Position

log = get_logger("feedback.journal")


@dataclass(frozen=True, slots=True)
class JournalEntry:
    """One completed trade, with prediction and outcome side by side."""

    position_id: str
    symbol: str
    strategy: str
    regime_label: str
    predicted_move_pct: float | None
    actual_move_pct: float | None
    predicted_iv: float | None
    realized_vol: float | None
    strategy_score: float
    confidence: float
    expected_edge: float
    pnl: float
    return_on_risk: float | None
    exit_reason: str
    holding_days: float
    attribution: dict[str, Any]

    @property
    def move_forecast_error(self) -> float | None:
        """Signed error in the expected-move forecast, in fractions of spot."""
        if self.predicted_move_pct is None or self.actual_move_pct is None:
            return None
        return abs(self.actual_move_pct) - self.predicted_move_pct

    @property
    def thesis_confirmed(self) -> bool | None:
        """Did the trade profit for the reason it was placed?

        A long-volatility trade should make its money from the underlying's
        move; a short-premium trade from time decay. Profit driven mainly by a
        different factor is a win, but not evidence the thesis was right.
        """
        if self.pnl <= 0:
            return False
        driver = self.attribution.get("primary_driver")
        if driver is None:
            return None
        long_vol = self.strategy in {"long_straddle", "long_strangle"}
        short_vol = self.strategy == "defined_risk_range"
        if long_vol:
            return driver in {"underlying_move", "volatility"}
        if short_vol:
            return driver in {"time_decay", "volatility"}
        return driver == "underlying_move"

    def to_dict(self) -> dict[str, Any]:
        return {
            "position_id": self.position_id,
            "symbol": self.symbol,
            "strategy": self.strategy,
            "regime_label": self.regime_label,
            "predicted_move_pct": self.predicted_move_pct,
            "actual_move_pct": self.actual_move_pct,
            "move_forecast_error": self.move_forecast_error,
            "predicted_iv": self.predicted_iv,
            "realized_vol": self.realized_vol,
            "strategy_score": self.strategy_score,
            "confidence": self.confidence,
            "expected_edge": self.expected_edge,
            "pnl": round(self.pnl, 2),
            "return_on_risk": self.return_on_risk,
            "exit_reason": self.exit_reason,
            "holding_days": round(self.holding_days, 2),
            "thesis_confirmed": self.thesis_confirmed,
            "attribution": self.attribution,
        }


class TradeJournal:
    """Builds journal entries and persists them to the feature store."""

    def __init__(self, store: FeatureStore | None = None) -> None:
        self.store = store
        self.entries: list[JournalEntry] = []

    def record(
        self, position: Position, realized_vol: float | None = None, exit_iv: float | None = None
    ) -> JournalEntry:
        actual_move = None
        if position.underlying_exit and position.underlying_entry > 0:
            actual_move = (
                position.underlying_exit - position.underlying_entry
            ) / position.underlying_entry

        attribution = (
            attribute(position, position.underlying_exit, exit_iv).to_dict()
            if position.underlying_exit is not None
            else {}
        )

        entry = JournalEntry(
            position_id=position.position_id,
            symbol=position.symbol,
            strategy=position.strategy,
            regime_label=position.regime_label,
            predicted_move_pct=position.predicted_move_pct,
            actual_move_pct=actual_move,
            predicted_iv=position.predicted_iv,
            realized_vol=realized_vol,
            strategy_score=position.strategy_score,
            confidence=position.confidence,
            expected_edge=position.expected_edge,
            pnl=position.pnl,
            return_on_risk=position.return_on_risk,
            exit_reason=str(position.exit_reason) if position.exit_reason else "unknown",
            holding_days=position.holding_days,
            attribution=attribution,
        )
        self.entries.append(entry)
        log.debug("journal entry recorded", strategy=entry.strategy, pnl=round(entry.pnl, 2))
        return entry

    def summary(self) -> dict[str, Any]:
        if not self.entries:
            return {"entries": 0}
        confirmed = [e for e in self.entries if e.thesis_confirmed is True]
        errors = [e.move_forecast_error for e in self.entries if e.move_forecast_error is not None]
        wins = [e for e in self.entries if e.pnl > 0]
        return {
            "entries": len(self.entries),
            "wins": len(wins),
            "thesis_confirmed": len(confirmed),
            "thesis_confirmation_rate": round(len(confirmed) / max(1, len(wins)), 4),
            "mean_move_forecast_error": round(sum(errors) / len(errors), 5) if errors else None,
            "note": (
                "thesis_confirmation_rate is the share of *winning* trades that won "
                "for the reason the strategy predicted. A high win rate with a low "
                "confirmation rate means the strategy is being paid for something "
                "other than its stated edge."
            ),
        }


__all__ = ["JournalEntry", "TradeJournal"]
