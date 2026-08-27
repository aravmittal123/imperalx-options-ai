"""Bear put debit spread — buy a put, sell a lower-strike put.

**Thesis.** The underlying falls moderately by expiration.  The exact mirror of
:mod:`imperalx.strategies.bull_call_spread`.

**Why a spread rather than a long put.**  Same argument as the bull call, with
one asymmetry worth knowing: because of the equity put skew, the put you buy is
relatively *more* expensive than the equivalent call, and the put you sell is
relatively more expensive too.  Selling the lower strike therefore finances a
larger share of the position than the call-side mirror does — bear put spreads
tend to price at a better debit-to-width than bull call spreads of the same
delta.  That is a structural feature of the skew, not an edge, and the shared
edge model prices both from the chain's own quotes so neither gets flattered.

**Payoff (per contract, x100).**

* max loss  = debit paid — realised at or above the long strike
* max profit = width − debit — realised at or below the short strike
* break-even = long strike − debit

**Regime.** Restricted to the ``bearish`` trend regime.

All mechanics live in :class:`~imperalx.strategies.vertical.DebitVerticalSpread`.
"""

from __future__ import annotations

from imperalx.data.schemas import OptionRight, TrendState
from imperalx.strategies.vertical import DebitVerticalSpread


class BearPutSpread(DebitVerticalSpread):
    """Long higher-strike put, short lower-strike put, same expiration."""

    key = "bear_put_spread"
    direction = "bearish"
    right = OptionRight.PUT
    short_strike_sign = -1  # short strike sits BELOW the long strike
    trend = TrendState.BEARISH

    def name(self) -> str:
        return self.key


__all__ = ["BearPutSpread"]
