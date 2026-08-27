"""Volatility skew.

Equity index options carry a persistent put skew: downside strikes trade at
higher implied volatility than upside strikes, because the demand for crash
protection is structural.  Two consequences ImperalX cares about:

1. **A strangle is not symmetric.**  Buying a 30-delta put and a 30-delta call
   costs more on the put side and puts the break-evens at unequal distances.
   The strangle plugin must price both legs, never assume symmetry.
2. **Skew is a signal.**  Unusually steep put skew relative to its own history
   is a positioning/stress read; flattening skew into an event often means the
   market has stopped paying for protection.

Measured two ways, preferring the first:

* **25-delta risk reversal** — ``IV(25d put) - IV(25d call)``.  The standard
  measure, and delta-based so it self-adjusts across volatility levels.
* **Fixed-strike-band fallback** — used when the chain has no deltas.  Cruder,
  and the returned :class:`SkewReading` says which method produced it.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date
from typing import Literal

from imperalx.config import ImpliedVolConfig, SkewConfig
from imperalx.data.schemas import OptionChain, OptionContract, OptionRight
from imperalx.volatility.implied import contract_iv

SkewState = Literal["put_skew", "call_skew", "flat", "unknown"]


@dataclass(frozen=True, slots=True)
class SkewReading:
    value: float | None  # IV(put wing) - IV(call wing)
    state: SkewState
    method: str  # "25_delta" | "strike_band" | "unavailable"
    put_iv: float | None = None
    call_iv: float | None = None
    atm_iv: float | None = None

    @property
    def normalized(self) -> float | None:
        """Skew relative to the ATM level, comparable across symbols."""
        if self.value is None or not self.atm_iv:
            return None
        return self.value / self.atm_iv

    def to_dict(self) -> dict[str, object]:
        return {
            "value": _r(self.value),
            "normalized": _r(self.normalized),
            "state": self.state,
            "method": self.method,
            "put_iv": _r(self.put_iv),
            "call_iv": _r(self.call_iv),
            "atm_iv": _r(self.atm_iv),
        }


def _nearest_by_delta(
    contracts: list[OptionContract], target_abs_delta: float
) -> OptionContract | None:
    with_delta = [c for c in contracts if c.greeks.delta is not None]
    if not with_delta:
        return None
    return min(with_delta, key=lambda c: abs(abs(c.greeks.delta or 0.0) - target_abs_delta))


def _nearest_by_strike(
    contracts: list[OptionContract], target_strike: float
) -> OptionContract | None:
    if not contracts:
        return None
    return min(contracts, key=lambda c: abs(c.strike - target_strike))


def measure(
    chain: OptionChain,
    expiration: date,
    cfg: SkewConfig,
    iv_cfg: ImpliedVolConfig,
    asof: date | None = None,
    flat_threshold: float = 0.01,
) -> SkewReading:
    """Skew for one expiration, preferring the delta-based measure."""
    asof_date = asof or chain.asof.date()
    spot = chain.underlying_price
    calls = chain.calls(expiration)
    puts = chain.puts(expiration)
    if not calls or not puts:
        return SkewReading(None, "unknown", "unavailable")

    atm_call = _nearest_by_strike(calls, spot)
    atm_iv = contract_iv(atm_call, spot, asof_date, iv_cfg) if atm_call else None

    # ---- preferred: 25-delta risk reversal ----
    put_wing = _nearest_by_delta(puts, cfg.delta_wings)
    call_wing = _nearest_by_delta(calls, cfg.delta_wings)
    method = "25_delta"

    # ---- fallback: fixed strike band ----
    if put_wing is None or call_wing is None:
        put_wing = _nearest_by_strike(puts, spot * (1 - cfg.strike_band))
        call_wing = _nearest_by_strike(calls, spot * (1 + cfg.strike_band))
        method = "strike_band"

    if put_wing is None or call_wing is None:
        return SkewReading(None, "unknown", "unavailable", atm_iv=atm_iv)

    put_iv = contract_iv(put_wing, spot, asof_date, iv_cfg)
    call_iv = contract_iv(call_wing, spot, asof_date, iv_cfg)
    if put_iv is None or call_iv is None:
        return SkewReading(
            None, "unknown", "unavailable", put_iv=put_iv, call_iv=call_iv, atm_iv=atm_iv
        )

    value = put_iv - call_iv
    if value > flat_threshold:
        state: SkewState = "put_skew"
    elif value < -flat_threshold:
        state = "call_skew"
    else:
        state = "flat"
    return SkewReading(value, state, method, put_iv=put_iv, call_iv=call_iv, atm_iv=atm_iv)


def wing_iv_at_delta(
    chain: OptionChain,
    expiration: date,
    target_delta: float,
    right: OptionRight,
    iv_cfg: ImpliedVolConfig,
    asof: date | None = None,
) -> tuple[float, float] | None:
    """``(strike, iv)`` of the contract nearest ``target_delta``.

    Strategies specified in delta terms use this so their legs are priced at the
    *actual* skewed IV of the strike they will trade, not at the ATM level.
    """
    asof_date = asof or chain.asof.date()
    pool = chain.calls(expiration) if right is OptionRight.CALL else chain.puts(expiration)
    pick = _nearest_by_delta(pool, abs(target_delta))
    if pick is None:
        return None
    iv = contract_iv(pick, chain.underlying_price, asof_date, iv_cfg)
    return (pick.strike, iv) if iv is not None else None


def skew_slope_per_strike(
    chain: OptionChain, expiration: date, iv_cfg: ImpliedVolConfig, asof: date | None = None
) -> float | None:
    """Least-squares slope of IV against log-moneyness.

    A single number summarising how steeply the smile tilts; used as a regime
    feature rather than a trade signal.
    """
    import math

    asof_date = asof or chain.asof.date()
    spot = chain.underlying_price
    xs: list[float] = []
    ys: list[float] = []
    for c in chain.for_expiration(expiration):
        iv = contract_iv(c, spot, asof_date, iv_cfg)
        if iv is None or c.strike <= 0 or spot <= 0:
            continue
        xs.append(math.log(c.strike / spot))
        ys.append(iv)
    if len(xs) < 5:
        return None
    n = len(xs)
    mx = sum(xs) / n
    my = sum(ys) / n
    denom = sum((x - mx) ** 2 for x in xs)
    if denom <= 0:
        return None
    return sum((x - mx) * (y - my) for x, y in zip(xs, ys, strict=True)) / denom


def _r(v: float | None) -> float | None:
    return None if v is None else round(v, 5)


__all__ = ["SkewReading", "SkewState", "measure", "skew_slope_per_strike", "wing_iv_at_delta"]
