"""Expected value and probability of profit under a forecast distribution.

Every strategy in ImperalX estimates its edge the same way, which is what makes
a straddle's edge comparable to a vertical spread's:

    The market prices these contracts using **implied** volatility.
    We hold a different forecast of the terminal distribution.
    Edge is the expected payoff under *our* forecast, minus what we paid.

Concretely: terminal price is modelled lognormal with our forecast volatility
and a drift taken from the regime, the structure's expiration payoff is
integrated against that density, and the entry cost (fills and fees, not mids)
is subtracted.  Edge is then normalised by notional so it is a comparable
fraction across strategies and underlyings.

**What this is not.**  It is a model estimate, not a measurement.  It inherits
the lognormal assumption, which is wrong in the left tail and especially wrong
across a binary event — precisely where a straddle lives.  This is why the
scorer weights ``expected_edge`` at 0.30 rather than 1.0, why the risk engine
gates independently of it, and why a positive number here is a *reason to
consider* a trade rather than a reason to take one.  ``docs/strategy_research.md``
records the assumption explicitly.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np

from imperalx.data.schemas import TrendState
from imperalx.errors import CalculationError
from imperalx.options.greeks import year_fraction
from imperalx.strategies.models import OptionLeg

#: Grid resolution for the numerical integration. 1201 points across ±6 sigma
#: keeps the discretisation error well under a basis point of notional.
GRID_POINTS = 1201
GRID_SIGMAS = 6.0


@dataclass(frozen=True, slots=True)
class EdgeEstimate:
    """Result of one expected-value calculation."""

    expected_pnl: float  # dollars per contract, net of entry cost and fees
    expected_edge: float  # expected_pnl / (spot * multiplier) — comparable
    probability_of_profit: float
    expected_win: float
    expected_loss: float
    forecast_vol: float
    drift: float

    @property
    def edge_per_dollar_risked(self) -> float | None:
        if self.expected_loss >= -1e-9:
            return None
        return self.expected_pnl / abs(self.expected_loss)

    def to_dict(self) -> dict[str, float]:
        return {
            "expected_pnl": round(self.expected_pnl, 4),
            "expected_edge": round(self.expected_edge, 6),
            "probability_of_profit": round(self.probability_of_profit, 4),
            "expected_win": round(self.expected_win, 4),
            "expected_loss": round(self.expected_loss, 4),
            "forecast_vol": round(self.forecast_vol, 4),
            "drift": round(self.drift, 5),
        }


def lognormal_grid(
    spot: float, vol: float, days: int, drift: float = 0.0
) -> tuple[np.ndarray, np.ndarray]:
    """``(prices, probabilities)`` for the terminal distribution.

    Probabilities are normalised to sum to 1, so truncating the tails at
    ±6 sigma does not leak probability mass.
    """
    if spot <= 0:
        raise CalculationError("spot must be positive", spot=spot)
    if vol <= 0:
        raise CalculationError("forecast volatility must be positive", vol=vol)
    if days <= 0:
        raise CalculationError("days to expiry must be positive", days=days)

    T = year_fraction(days)
    sigma_t = vol * math.sqrt(T)
    mu = (drift - 0.5 * vol * vol) * T

    lo = math.log(spot) + mu - GRID_SIGMAS * sigma_t
    hi = math.log(spot) + mu + GRID_SIGMAS * sigma_t
    log_prices = np.linspace(lo, hi, GRID_POINTS)
    prices = np.exp(log_prices)

    z = (log_prices - (math.log(spot) + mu)) / sigma_t
    density = np.exp(-0.5 * z * z)
    probs = density / density.sum()
    return prices, probs


def structure_payoff(
    legs: Sequence[OptionLeg], prices: np.ndarray, entry_cash: float
) -> np.ndarray:
    """Expiration P&L of a structure across a price grid, per 1 contract."""
    payoff = np.zeros_like(prices)
    for leg in legs:
        if leg.right.value == "call":
            intrinsic = np.maximum(0.0, prices - leg.strike)
        else:
            intrinsic = np.maximum(0.0, leg.strike - prices)
        payoff += leg.signed_quantity * intrinsic * leg.multiplier
    return payoff + entry_cash


def regime_drift(trend: TrendState, forecast_vol: float, strength: float = 0.35) -> float:
    """A deliberately small annualised drift implied by the trend regime.

    Scaled to a fraction of forecast volatility rather than set as a fixed
    percentage, so it stays proportionate on both a 12%-vol index and a 60%-vol
    single name.  ``strength=0.35`` means a bullish regime is worth roughly a
    0.35 Sharpe of assumed drift — optimistic enough to matter, modest enough
    that directional strategies cannot manufacture edge out of it.
    """
    if trend is TrendState.BULLISH:
        return strength * forecast_vol
    if trend is TrendState.BEARISH:
        return -strength * forecast_vol
    return 0.0


def estimate_edge(
    legs: Sequence[OptionLeg],
    spot: float,
    forecast_vol: float,
    days: int,
    *,
    drift: float = 0.0,
    fees: float = 0.0,
    multiplier: int = 100,
) -> EdgeEstimate:
    """Expected P&L of a structure under a lognormal forecast."""
    if not legs:
        raise CalculationError("cannot estimate edge for an empty structure")

    prices, probs = lognormal_grid(spot, forecast_vol, days, drift)
    entry_cash = sum(leg.cash_flow for leg in legs) - fees
    payoff = structure_payoff(legs, prices, entry_cash)

    expected_pnl = float(np.sum(payoff * probs))
    win_mask = payoff > 0
    p_win = float(np.sum(probs[win_mask]))
    expected_win = (
        float(np.sum(payoff[win_mask] * probs[win_mask]) / p_win) if p_win > 1e-12 else 0.0
    )
    loss_mask = ~win_mask
    p_loss = float(np.sum(probs[loss_mask]))
    expected_loss = (
        float(np.sum(payoff[loss_mask] * probs[loss_mask]) / p_loss) if p_loss > 1e-12 else 0.0
    )

    notional = spot * multiplier
    return EdgeEstimate(
        expected_pnl=expected_pnl,
        expected_edge=expected_pnl / notional if notional > 0 else 0.0,
        probability_of_profit=p_win,
        expected_win=expected_win,
        expected_loss=expected_loss,
        forecast_vol=forecast_vol,
        drift=drift,
    )


def forecast_volatility(
    realized: float | None,
    implied: float | None,
    *,
    realized_weight: float = 0.70,
) -> float | None:
    """Blend realized and implied vol into a forward forecast.

    Weighted toward realized because implied is what we are trading *against* —
    forecasting with implied would make every edge estimate mechanically zero.
    Falls back to whichever input exists, and returns ``None`` when neither
    does rather than inventing a level.
    """
    if realized is None and implied is None:
        return None
    if realized is None:
        return implied
    if implied is None:
        return realized
    return realized_weight * realized + (1.0 - realized_weight) * implied


def required_move(break_evens: Sequence[float], spot: float) -> float | None:
    """Fractional move to the nearest break-even."""
    if not break_evens or spot <= 0:
        return None
    nearest = min(break_evens, key=lambda b: abs(b - spot))
    return abs(nearest - spot) / spot


def transaction_cost_ratio(legs: Sequence[OptionLeg], fees: float, multiplier: int = 100) -> float:
    """Total friction (half-spreads crossed + fees) as a fraction of gross premium.

    The number a strategy has to *overcome* before its thesis matters at all.
    """
    gross = sum(leg.mid_price * leg.quantity * multiplier for leg in legs)
    if gross <= 0:
        return 1.0
    slippage = sum(abs(leg.entry_price - leg.mid_price) * leg.quantity * multiplier for leg in legs)
    return float(min(1.0, (slippage + fees) / gross))


__all__ = [
    "EdgeEstimate",
    "estimate_edge",
    "forecast_volatility",
    "lognormal_grid",
    "regime_drift",
    "required_move",
    "structure_payoff",
    "transaction_cost_ratio",
]
