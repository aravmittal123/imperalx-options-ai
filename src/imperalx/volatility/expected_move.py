"""Expected-move estimation.

"How far is this thing likely to move by expiration?" is the single most
important number for a volatility strategy, and there is no canonical way to
compute it — so ImperalX computes it three ways and makes the method an explicit
configuration choice rather than an implementation detail.

``atm_straddle``
    Price of the ATM straddle, times a haircut.  The raw straddle price
    systematically **overstates** the expected absolute move (it is roughly
    1.25x the true E|move| under a lognormal), hence
    ``volatility.expected_move.straddle_multiplier``, default 0.85.
    Market-derived, so it embeds the skew and event premium the market actually
    charges.

``iv_scaled``
    ``IV * sqrt(T)`` — the model answer.  Clean, but it inherits every flaw of
    the IV reading and assumes lognormality, which is wrong precisely around
    binary events.

``max``
    The larger of the two.  A conservative choice for *risk* questions (how far
    could this go?), a poor one for *edge* questions (it inflates the hurdle a
    long-premium trade must clear).

Every function returns a fraction of spot; convert with :func:`to_absolute`.
"""

from __future__ import annotations

import math
from datetime import date

from imperalx.config import ExpectedMoveConfig
from imperalx.data.schemas import OptionChain
from imperalx.errors import CalculationError
from imperalx.options.greeks import year_fraction
from imperalx.volatility.implied import straddle_price

#: E|X| for X ~ N(0, s) is s*sqrt(2/pi); the straddle prices ~s*sqrt(2/pi)*e^... .
#: The theoretical ratio of straddle price to E|move| under BS is ~1.253.
STRADDLE_TO_EXPECTED_MOVE = math.sqrt(2.0 / math.pi)


def from_straddle(chain: OptionChain, expiration: date, cfg: ExpectedMoveConfig) -> float | None:
    """Expected move as a fraction of spot, from the ATM straddle price."""
    priced = straddle_price(chain, expiration)
    if priced is None:
        return None
    price, _strike = priced
    spot = chain.underlying_price
    if spot <= 0:
        return None
    return (price / spot) * cfg.straddle_multiplier


def from_iv(iv: float, days_to_expiry: int) -> float:
    """``IV * sqrt(T)`` expected move as a fraction of spot."""
    if iv <= 0:
        raise CalculationError("implied volatility must be positive", iv=iv)
    if days_to_expiry <= 0:
        return 0.0
    return iv * math.sqrt(year_fraction(days_to_expiry))


def expected_absolute_move(iv: float, days_to_expiry: int) -> float:
    """``E|move|`` under a lognormal — the *mean absolute* move, which is smaller
    than the 1-sigma move by ``sqrt(2/pi)`` ~ 0.798.

    Long-premium strategies must clear the mean absolute move to break even on
    average, so this is the honest hurdle, not the 1-sigma number."""
    return from_iv(iv, days_to_expiry) * STRADDLE_TO_EXPECTED_MOVE


def compute(
    chain: OptionChain | None,
    expiration: date,
    iv: float | None,
    days_to_expiry: int,
    cfg: ExpectedMoveConfig,
) -> tuple[float | None, str]:
    """Expected move by the configured method, plus the method actually used.

    Falls back gracefully and *reports* the fallback, so an audit entry always
    records which estimate a decision was based on.
    """
    straddle = from_straddle(chain, expiration, cfg) if chain is not None else None
    model = from_iv(iv, days_to_expiry) if iv and iv > 0 else None

    if cfg.method == "atm_straddle":
        if straddle is not None:
            return straddle, "atm_straddle"
        return (model, "iv_scaled_fallback") if model is not None else (None, "unavailable")

    if cfg.method == "iv_scaled":
        if model is not None:
            return model, "iv_scaled"
        return (
            (straddle, "atm_straddle_fallback") if straddle is not None else (None, "unavailable")
        )

    if cfg.method == "max":
        options = [
            (v, n) for v, n in ((straddle, "atm_straddle"), (model, "iv_scaled")) if v is not None
        ]
        if not options:
            return None, "unavailable"
        value, name = max(options, key=lambda t: t[0])
        return value, f"max({name})"

    raise CalculationError("unknown expected-move method", method=cfg.method)


def to_absolute(expected_move_pct: float, spot: float) -> float:
    return expected_move_pct * spot


def breakeven_distance(debit: float, spot: float, multiplier: int = 100) -> float:
    """Fractional move required for a long-premium structure to break even."""
    if spot <= 0:
        raise CalculationError("spot must be positive", spot=spot)
    return (debit / multiplier) / spot if multiplier > 1 else debit / spot


def move_edge(forecast_move_pct: float, priced_move_pct: float) -> float:
    """Forecast move minus market-priced move, as a fraction of spot.

    Positive means the market is charging less than our forecast — the
    precondition for buying premium.  This is the ``expected_edge`` input the
    scorer consumes, and it is computed here, never by the LLM.
    """
    return forecast_move_pct - priced_move_pct


__all__ = [
    "STRADDLE_TO_EXPECTED_MOVE",
    "breakeven_distance",
    "compute",
    "expected_absolute_move",
    "from_iv",
    "from_straddle",
    "move_edge",
    "to_absolute",
]
