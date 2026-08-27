"""P&L attribution.

Total P&L answers "did we make money".  These functions answer the question that
actually improves a strategy: *where did the money come from, and was it the
reason we placed the trade?*

A long straddle that made money because the underlying moved is a working
thesis.  One that made the same money because implied volatility rose while the
underlying sat still got lucky, and will not repeat.  Attribution separates the
two, and the feedback layer records both so the difference shows up in the
research statistics rather than being averaged away.

Attribution is a first-order Greek decomposition and does not sum exactly to
realised P&L; the residual is reported explicitly as ``unexplained`` rather than
being quietly folded into one of the named terms.
"""

from __future__ import annotations

from dataclasses import dataclass

from imperalx.portfolio.positions import Position


@dataclass(frozen=True, slots=True)
class PnLAttribution:
    total: float
    delta_pnl: float  # from the underlying's move
    vega_pnl: float  # from the change in implied volatility
    theta_pnl: float  # from time passing
    unexplained: float  # gamma, second-order terms, and model error

    @property
    def explained_fraction(self) -> float:
        if abs(self.total) < 1e-9:
            return 1.0
        return 1.0 - abs(self.unexplained) / abs(self.total)

    @property
    def primary_driver(self) -> str:
        parts = {
            "underlying_move": self.delta_pnl,
            "volatility": self.vega_pnl,
            "time_decay": self.theta_pnl,
            "other": self.unexplained,
        }
        return max(parts, key=lambda k: abs(parts[k]))

    def to_dict(self) -> dict[str, float | str]:
        return {
            "total": round(self.total, 2),
            "delta_pnl": round(self.delta_pnl, 2),
            "vega_pnl": round(self.vega_pnl, 2),
            "theta_pnl": round(self.theta_pnl, 2),
            "unexplained": round(self.unexplained, 2),
            "explained_fraction": round(self.explained_fraction, 3),
            "primary_driver": self.primary_driver,
        }


def attribute(
    position: Position,
    exit_underlying: float,
    exit_iv: float | None = None,
) -> PnLAttribution:
    """Decompose a closed position's P&L into first-order Greek contributions.

    Uses the Greeks recorded at *entry*, so this is a first-order approximation
    over the whole holding period. Accurate for small moves, increasingly rough
    for large ones — which the ``unexplained`` term makes visible instead of
    hiding.
    """
    total = position.pnl
    contracts = position.contracts
    multiplier = position.legs[0].multiplier if position.legs else 100

    move = exit_underlying - position.underlying_entry
    net_delta = sum((leg.delta or 0.0) * leg.signed_quantity for leg in position.legs)
    delta_pnl = net_delta * move * multiplier * contracts

    net_vega = sum((leg.vega or 0.0) * leg.signed_quantity for leg in position.legs)
    iv_change = (
        (exit_iv - position.predicted_iv) * 100.0
        if (exit_iv is not None and position.predicted_iv is not None)
        else 0.0
    )
    vega_pnl = net_vega * iv_change * contracts

    net_theta = sum((leg.theta or 0.0) * leg.signed_quantity for leg in position.legs)
    theta_pnl = net_theta * position.holding_days * multiplier * contracts

    return PnLAttribution(
        total=total,
        delta_pnl=delta_pnl,
        vega_pnl=vega_pnl,
        theta_pnl=theta_pnl,
        unexplained=total - delta_pnl - vega_pnl - theta_pnl,
    )


def daily_returns(equity_curve: list[float]) -> list[float]:
    """Simple returns from an equity series."""
    out: list[float] = []
    for prev, cur in zip(equity_curve[:-1], equity_curve[1:], strict=True):
        out.append((cur - prev) / prev if prev > 0 else 0.0)
    return out


def cumulative_pnl(positions: list[Position]) -> list[tuple[str, float]]:
    """Running realised P&L by exit time, for the equity chart."""
    closed = sorted(
        (p for p in positions if p.exit_time is not None),
        key=lambda p: p.exit_time,  # type: ignore[arg-type,return-value]
    )
    running = 0.0
    out: list[tuple[str, float]] = []
    for p in closed:
        running += p.realized_pnl or 0.0
        out.append((p.exit_time.isoformat(), round(running, 2)))  # type: ignore[union-attr]
    return out


__all__ = ["PnLAttribution", "attribute", "cumulative_pnl", "daily_returns"]
