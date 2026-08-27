"""Fill-price modelling.

The gap between "the mid was 2.50" and "we paid 2.62" is where a large share of
backtested option edge disappears.  This module is the single place that gap is
modelled, so the backtester and the live execution layer use *the same*
assumptions — a discrepancy between them is the classic way a strategy looks
profitable in research and is not in production.

Model: you cross a configurable fraction of the spread (default half), plus an
extra tick when liquidity is poor, plus commissions and regulatory fees.  It is
optimistic against a real market in fast conditions, and ``docs/backtesting.md``
says so.
"""

from __future__ import annotations

from dataclasses import dataclass

from imperalx.config import CostConfig
from imperalx.data.schemas import OptionContract, OrderSide, Quote
from imperalx.errors import CalculationError


@dataclass(frozen=True, slots=True)
class FillEstimate:
    price: float  # per-share price, i.e. before the 100x multiplier
    reference_mid: float
    slippage: float  # per share, always >= 0
    crossed_spread: bool

    def total_cost(self, quantity: int, multiplier: int = 100) -> float:
        """Signed dollar cost of the fill, excluding fees."""
        return self.price * quantity * multiplier


def estimate_fill(
    quote: Quote,
    side: OrderSide,
    costs: CostConfig,
    liquidity_score: float = 1.0,
) -> FillEstimate:
    """Expected fill price when crossing part of the spread.

    Buys fill above mid, sells below.  A poor liquidity score adds
    ``illiquidity_penalty_ticks`` in the adverse direction.
    """
    if not quote.is_tradeable:
        raise CalculationError(
            "cannot estimate a fill from a one-sided or crossed quote",
            bid=quote.bid,
            ask=quote.ask,
            symbol=quote.symbol,
        )
    mid = quote.mid
    half_spread = quote.spread / 2.0
    penalty = (
        costs.illiquidity_penalty_ticks
        * costs.tick_size
        * (1.0 - min(1.0, max(0.0, liquidity_score)))
    )
    adverse = half_spread * costs.slippage_spread_fraction + penalty

    if side is OrderSide.BUY:
        price = min(quote.ask, mid + adverse)
    else:
        price = max(quote.bid, mid - adverse)

    price = max(0.0, round(price / costs.tick_size) * costs.tick_size)
    return FillEstimate(
        price=price,
        reference_mid=mid,
        slippage=abs(price - mid),
        crossed_spread=abs(price - mid) >= half_spread - 1e-9,
    )


def fees_for(contracts: int, costs: CostConfig) -> float:
    """Commission plus regulatory fees for ``contracts`` contracts, one way."""
    if contracts < 0:
        raise CalculationError("contract count must be non-negative", contracts=contracts)
    return contracts * (costs.commission_per_contract + costs.regulatory_fee_per_contract)


def round_to_tick(price: float, tick: float = 0.01) -> float:
    if tick <= 0:
        raise CalculationError("tick size must be positive", tick=tick)
    return round(round(price / tick) * tick, 10)


def limit_price(
    mid: float,
    side: OrderSide,
    rule: str,
    edge_ticks: int,
    tick: float,
    quote: Quote | None = None,
) -> float:
    """Limit price for a live order under the configured rule.

    ``mid``               post at mid and wait
    ``mid_plus_edge``     mid plus a few ticks toward the market — the default,
                          it fills reliably without paying the full spread
    ``marketable``        cross fully; fills now, costs the most
    """
    if rule == "mid":
        return round_to_tick(mid, tick)
    if rule == "mid_plus_edge":
        offset = edge_ticks * tick
        return round_to_tick(mid + offset if side is OrderSide.BUY else mid - offset, tick)
    if rule == "marketable":
        if quote is None or not quote.is_tradeable:
            raise CalculationError("marketable limit needs a two-sided quote")
        return round_to_tick(quote.ask if side is OrderSide.BUY else quote.bid, tick)
    raise CalculationError("unknown limit price rule", rule=rule)


def net_debit_credit(
    legs: list[tuple[OptionContract, OrderSide, int]],
    costs: CostConfig,
    liquidity_score: float = 1.0,
) -> float:
    """Net per-share debit (positive) or credit (negative) for a multi-leg structure."""
    total = 0.0
    for contract, side, qty in legs:
        if contract.quote is None:
            raise CalculationError("leg has no quote", occ=contract.symbol)
        fill = estimate_fill(contract.quote, side, costs, liquidity_score)
        sign = 1.0 if side is OrderSide.BUY else -1.0
        total += sign * fill.price * qty
    return total


__all__ = [
    "FillEstimate",
    "estimate_fill",
    "fees_for",
    "limit_price",
    "net_debit_credit",
    "round_to_tick",
]
