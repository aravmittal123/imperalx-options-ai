"""Bull call debit spread — buy a call, sell a higher-strike call.

**Thesis.** The underlying rises moderately by expiration.

**Why this and not a long call.**  A long call is two bets in one: that price
rises *and* that implied volatility does not fall.  Selling the upper strike
finances part of the purchase, which reduces the debit, reduces theta decay, and
cuts net vega close to zero.  What you give up is everything above the short
strike.  For a *moderate* directional view — which is the only kind a regime
classifier can honestly support — that is the right trade: you were never going
to be paid for the tail you sold, and you stop paying for it.

**Payoff (per contract, x100).**

* max loss  = debit paid — realised at or below the long strike
* max profit = width − debit — realised at or above the short strike
* break-even = long strike + debit

**Regime.** Restricted to the ``bullish`` trend regime in
``configs/strategies.yaml``.  Bought in a bearish or neutral regime this is just
an expensive way to be wrong, and the drift assumption in the edge model would
be actively misleading.

All mechanics live in :class:`~imperalx.strategies.vertical.DebitVerticalSpread`.
"""

from __future__ import annotations

from imperalx.data.schemas import OptionRight, TrendState
from imperalx.strategies.vertical import DebitVerticalSpread


class BullCallSpread(DebitVerticalSpread):
    """Long lower-strike call, short higher-strike call, same expiration."""

    key = "bull_call_spread"
    direction = "bullish"
    right = OptionRight.CALL
    short_strike_sign = 1  # short strike sits ABOVE the long strike
    trend = TrendState.BULLISH

    def name(self) -> str:
        return self.key


__all__ = ["BullCallSpread"]
