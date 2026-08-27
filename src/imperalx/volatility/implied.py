"""Implied volatility: reading it, and computing it when the provider omits it.

Providers are inconsistent — some return IV per contract, some return it only
for part of the chain, some return nothing.  This module normalises that:

* if a contract carries a provider IV, use it;
* otherwise invert Black–Scholes from the contract's **mid** price;
* if neither works, report the contract as having no IV rather than substituting
  a neighbour's — a fabricated IV propagates into expected move, into strategy
  scoring, and eventually into a trade.

The ATM reading is a *vega-weighted* average of near-the-money contracts rather
than a single strike, which makes it far less jumpy when one contract has a wide
or stale quote.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from datetime import date

from imperalx.config import ImpliedVolConfig
from imperalx.data.schemas import OptionChain, OptionContract, OptionRight
from imperalx.errors import InsufficientDataError
from imperalx.logging import get_logger
from imperalx.options import greeks as bs

log = get_logger("volatility.implied")


def contract_iv(
    contract: OptionContract,
    spot: float,
    asof: date,
    cfg: ImpliedVolConfig,
) -> float | None:
    """Best available IV for one contract, or ``None``.

    Never guesses.  ``None`` is a first-class answer that downstream code must
    handle explicitly.
    """
    if contract.implied_volatility and contract.implied_volatility > 0:
        return float(contract.implied_volatility)

    if not contract.is_quoted:
        return None

    mid = contract.mid
    if mid <= 0:
        return None

    dte = contract.dte(asof)
    if dte <= 0:
        return None

    return bs.implied_volatility(
        target_price=mid,
        S=spot,
        K=contract.strike,
        T=bs.year_fraction(dte),
        r=cfg.risk_free_rate,
        right=contract.right,
        q=cfg.dividend_yield,
        tolerance=cfg.solver_tolerance,
        max_iterations=cfg.solver_max_iterations,
    )


def atm_contracts(chain: OptionChain, expiration: date, band: float) -> list[OptionContract]:
    """Contracts whose strike is within ``band`` (fractional) of spot."""
    spot = chain.underlying_price
    lo, hi = spot * (1 - band), spot * (1 + band)
    return [c for c in chain.for_expiration(expiration) if lo <= c.strike <= hi]


def atm_implied_volatility(
    chain: OptionChain,
    expiration: date,
    cfg: ImpliedVolConfig,
    asof: date | None = None,
) -> float | None:
    """Vega-weighted ATM implied volatility for one expiration.

    Returns ``None`` when fewer than ``min_contracts_for_reading`` contracts
    yield a usable IV — a thin reading is worse than no reading, because it
    looks equally authoritative downstream.
    """
    asof_date = asof or chain.asof.date()
    spot = chain.underlying_price
    candidates = atm_contracts(chain, expiration, cfg.atm_moneyness_band)
    if not candidates:
        return None

    readings: list[tuple[float, float]] = []  # (iv, weight)
    dte = (expiration - asof_date).days
    T = bs.year_fraction(max(dte, 0))

    for contract in candidates:
        iv = contract_iv(contract, spot, asof_date, cfg)
        if iv is None or iv <= 0:
            continue
        vega = contract.greeks.vega
        if vega is None and T > 0:
            vega = bs.greeks(
                spot, contract.strike, T, cfg.risk_free_rate, iv, contract.right, cfg.dividend_yield
            ).vega
        weight = max(1e-6, float(vega or 1e-6))
        # De-weight contracts with poor quotes so a wide market cannot dominate.
        if contract.quote is not None:
            weight *= max(0.05, 1.0 - min(1.0, contract.quote.spread_pct * 4.0))
        readings.append((iv, weight))

    if len(readings) < cfg.min_contracts_for_reading:
        log.debug(
            "too few IV readings",
            expiration=str(expiration),
            got=len(readings),
            need=cfg.min_contracts_for_reading,
        )
        return None

    total_w = sum(w for _, w in readings)
    if total_w <= 0:
        return None
    return float(sum(iv * w for iv, w in readings) / total_w)


def iv_by_expiration(
    chain: OptionChain, cfg: ImpliedVolConfig, asof: date | None = None
) -> dict[date, float]:
    """ATM IV for every expiration that produces a usable reading."""
    out: dict[date, float] = {}
    for expiration in chain.expirations:
        iv = atm_implied_volatility(chain, expiration, cfg, asof)
        if iv is not None:
            out[expiration] = iv
    return out


def straddle_price(chain: OptionChain, expiration: date) -> tuple[float, float] | None:
    """(mid price, strike) of the ATM straddle, using the strike closest to spot.

    Returns ``None`` unless *both* legs have a two-sided quote — a straddle
    priced off one real leg and one stale one is not a straddle price.
    """
    spot = chain.underlying_price
    strikes = chain.strikes(expiration)
    if not strikes:
        return None
    strike = min(strikes, key=lambda k: abs(k - spot))
    call = chain.get(expiration, strike, OptionRight.CALL)
    put = chain.get(expiration, strike, OptionRight.PUT)
    if call is None or put is None or not call.is_quoted or not put.is_quoted:
        return None
    return call.mid + put.mid, strike


def iv_rank(current_iv: float, history: Sequence[float]) -> float | None:
    """Percentile rank of ``current_iv`` within a historical IV series (0..1)."""
    clean = [v for v in history if v is not None and v > 0]
    if len(clean) < 20:
        return None
    below = sum(1 for v in clean if v < current_iv)
    return round(below / len(clean), 4)


def iv_percentile_band(iv: float, low: float, high: float) -> str:
    if iv <= low:
        return "low"
    if iv >= high:
        return "high"
    return "normal"


def synthetic_forward(
    chain: OptionChain, expiration: date, rate: float, asof: date
) -> float | None:
    """Forward price implied by put–call parity at the ATM strike.

    Useful as a sanity check: if the parity forward disagrees badly with spot,
    the chain's quotes are stale or mismatched and IV readings from it should
    not be trusted.
    """
    priced = straddle_price(chain, expiration)
    if priced is None:
        return None
    _, strike = priced
    call = chain.get(expiration, strike, OptionRight.CALL)
    put = chain.get(expiration, strike, OptionRight.PUT)
    if call is None or put is None:
        return None
    dte = (expiration - asof).days
    if dte <= 0:
        return None
    discount = math.exp(-rate * bs.year_fraction(dte))
    return strike + (call.mid - put.mid) / discount


def require_iv(iv: float | None, symbol: str, context: str) -> float:
    """Convert an optional IV into a hard failure at the point of use."""
    if iv is None or iv <= 0:
        raise InsufficientDataError("no usable implied volatility", symbol=symbol, context=context)
    return iv


__all__ = [
    "atm_contracts",
    "atm_implied_volatility",
    "contract_iv",
    "iv_by_expiration",
    "iv_percentile_band",
    "iv_rank",
    "require_iv",
    "straddle_price",
    "synthetic_forward",
]
