"""Transaction-cost model for the backtester.

The single most common way an options backtest lies is by filling at the mid.
Options spreads are wide — often 2-8% of the option's price, far wider on
four-leg structures — and a strategy is charged that spread twice, on entry and
on exit. A backtest that ignores it will show edge that does not exist.

This module wraps :mod:`imperalx.options.quotes` so the backtester, the paper
simulator and the live limit-price logic all use the same assumptions. The
wrapper exists to add the round-trip accounting and the honest caveats, not to
introduce a second model.

**What this model still flatters, stated plainly.** It assumes you always fill
at the estimated price, that quotes do not move between decision and execution,
that size has no market impact, and that a four-leg structure fills as one
package. Real execution is worse than this on all four counts. Treat backtested
costs as a *lower bound* on real costs.
"""

from __future__ import annotations

from dataclasses import dataclass

from imperalx.config import CostConfig
from imperalx.data.schemas import OptionChain, OrderSide
from imperalx.errors import CalculationError
from imperalx.options.quotes import estimate_fill, fees_for
from imperalx.strategies.models import OptionLeg


@dataclass(frozen=True, slots=True)
class TradeCost:
    """Cost of one side of a trade (entry or exit)."""

    net_price: float  # per share; positive = paid, negative = received
    gross_cash: float  # dollars for the whole position
    fees: float
    slippage: float  # dollars of spread crossed
    reference_mid: float  # what the mid-price version would have cost

    @property
    def total(self) -> float:
        return self.gross_cash + self.fees

    @property
    def slippage_pct(self) -> float:
        gross = abs(self.reference_mid)
        return abs(self.slippage) / gross if gross > 0 else 0.0


def cost_of(
    legs: list[OptionLeg],
    chain: OptionChain,
    contracts: int,
    costs: CostConfig,
    liquidity_score: float = 1.0,
    *,
    closing: bool = False,
) -> TradeCost:
    """Cost of entering (or, with ``closing=True``, exiting) a structure.

    On exit every leg's side reverses, so a long leg is sold at the bid and a
    short leg is bought back at the ask — the adverse side, both times. That
    asymmetry is where round-trip cost actually accumulates.
    """
    by_symbol = {c.symbol: c for c in chain.contracts}
    multiplier = legs[0].multiplier if legs else 100

    net_price = 0.0
    mid_price = 0.0
    slippage_per_share = 0.0

    for leg in legs:
        contract = by_symbol.get(leg.symbol)
        if contract is None or contract.quote is None:
            raise CalculationError(
                "cannot cost a leg with no quote", leg=leg.symbol, closing=closing
            )
        side = leg.side
        if closing:
            side = OrderSide.SELL if leg.side is OrderSide.BUY else OrderSide.BUY

        fill = estimate_fill(contract.quote, side, costs, liquidity_score)
        sign = 1.0 if side is OrderSide.BUY else -1.0
        net_price += sign * fill.price * leg.quantity
        mid_price += sign * fill.reference_mid * leg.quantity
        slippage_per_share += fill.slippage * leg.quantity

    gross = net_price * contracts * multiplier
    return TradeCost(
        net_price=net_price,
        gross_cash=gross,
        fees=fees_for(contracts * len(legs), costs),
        slippage=slippage_per_share * contracts * multiplier,
        reference_mid=mid_price * contracts * multiplier,
    )


def round_trip_cost(entry: TradeCost, exit_: TradeCost) -> dict[str, float]:
    """Total friction paid on a completed trade."""
    return {
        "entry_fees": round(entry.fees, 2),
        "exit_fees": round(exit_.fees, 2),
        "total_fees": round(entry.fees + exit_.fees, 2),
        "entry_slippage": round(entry.slippage, 2),
        "exit_slippage": round(exit_.slippage, 2),
        "total_slippage": round(entry.slippage + exit_.slippage, 2),
        "total_friction": round(entry.fees + exit_.fees + entry.slippage + exit_.slippage, 2),
    }


def settlement_value(legs: list[OptionLeg], contracts: int, underlying_price: float) -> float:
    """Value of a structure at expiration.

    No spread and no commission: options that expire in the money settle by
    exercise/assignment. That is realistic for cash-settled index options and
    optimistic for equity options, where assignment brings a share position and
    a fee. The optimism is documented rather than modelled.
    """
    return sum(leg.value_at_expiry(underlying_price) for leg in legs) * contracts


__all__ = ["TradeCost", "cost_of", "round_trip_cost", "settlement_value"]
