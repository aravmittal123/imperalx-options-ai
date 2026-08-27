"""Portfolio exposure reporting.

The risk engine enforces exposure limits (see :mod:`imperalx.risk.exposure`).
This module *describes* exposure for humans — the dashboard, the CLI, and the
backtest report.  Kept separate so that changing a report never risks changing
a limit.
"""

from __future__ import annotations

from collections import defaultdict
from typing import Any

from imperalx.portfolio.positions import Position


def by_dimension(positions: list[Position]) -> dict[str, dict[str, float]]:
    """``max_loss`` exposure grouped by symbol, strategy, sector and event."""
    out: dict[str, dict[str, float]] = {
        "symbol": defaultdict(float),
        "strategy": defaultdict(float),
        "sector": defaultdict(float),
        "event": defaultdict(float),
        "expiration": defaultdict(float),
    }
    for p in positions:
        out["symbol"][p.symbol] += p.max_loss
        out["strategy"][p.strategy] += p.max_loss
        out["sector"][p.sector] += p.max_loss
        out["expiration"][p.expiration.isoformat()] += p.max_loss
        if p.event_key:
            out["event"][p.event_key] += p.max_loss
    return {
        k: {kk: round(vv, 2) for kk, vv in sorted(v.items(), key=lambda i: -i[1])}
        for k, v in out.items()
    }


def net_greeks(positions: list[Position]) -> dict[str, float | None]:
    """Portfolio-level Greeks, or ``None`` where any position lacks them.

    Returning ``None`` rather than a partial sum is deliberate: a "portfolio
    delta" computed from two of five positions is worse than no number, because
    it will be acted on as though it were complete.
    """
    totals = {"delta": 0.0, "vega": 0.0, "theta": 0.0}
    complete = {"delta": True, "vega": True, "theta": True}
    for p in positions:
        for greek in totals:
            values = [getattr(leg, greek) for leg in p.legs]
            if any(v is None for v in values):
                complete[greek] = False
                continue
            totals[greek] += (
                sum((v or 0.0) * leg.signed_quantity for v, leg in zip(values, p.legs, strict=True))
                * p.contracts
            )
    return {g: (round(totals[g], 4) if complete[g] else None) for g in totals}


def concentration_report(positions: list[Position], equity: float) -> dict[str, Any]:
    dims = by_dimension(positions)
    total = sum(p.max_loss for p in positions)
    largest = max(dims["symbol"].values()) if dims["symbol"] else 0.0
    return {
        "total_exposure": round(total, 2),
        "exposure_pct": round(total / equity, 5) if equity > 0 else 0.0,
        "position_count": len(positions),
        "largest_single_symbol": round(largest, 2),
        "largest_symbol_pct": round(largest / equity, 5) if equity > 0 else 0.0,
        "by_dimension": dims,
        "net_greeks": net_greeks(positions),
    }


__all__ = ["by_dimension", "concentration_report", "net_greeks"]
