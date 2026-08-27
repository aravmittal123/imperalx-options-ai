"""The liquidity gate.

:mod:`imperalx.options.liquidity` *measures* liquidity.  This module *decides*
whether the measurement is good enough to trade, which is a risk question and
therefore lives behind the veto.

Four independent rejections, because they fail in different ways:

* **Structure score** — the composite read; catches broadly bad markets.
* **Spread** — the cost you pay twice, on entry and exit.
* **Open interest / volume** — whether a market exists at all. A contract with
  a tight quote and 4 open interest has a tight quote because nobody has tested
  it.
* **Size vs open interest** — the check that catches the position which is fine
  against account equity and enormous relative to the contract's own market.
  This one caps size rather than blocking, because a smaller version of the
  same trade is genuinely fine.
"""

from __future__ import annotations

from imperalx.config import RiskConfig
from imperalx.data.schemas import MarketState, OptionContract
from imperalx.risk.veto import RiskCheck
from imperalx.strategies.models import StrategyCandidate


def evaluate(
    candidate: StrategyCandidate, market_state: MarketState, cfg: RiskConfig
) -> list[RiskCheck]:
    liq = cfg.liquidity
    checks: list[RiskCheck] = []

    score = candidate.liquidity_score
    if score < liq.min_liquidity_score:
        checks.append(
            RiskCheck.block(
                "liquidity_score",
                f"structure liquidity {score:.2f} is below the minimum "
                f"{liq.min_liquidity_score:.2f}",
                observed=score,
                limit=liq.min_liquidity_score,
            )
        )
    else:
        checks.append(
            RiskCheck.ok(
                "liquidity_score",
                f"liquidity {score:.2f}",
                observed=score,
                limit=liq.min_liquidity_score,
            )
        )

    contracts = _resolve_contracts(candidate, market_state)
    if not contracts:
        checks.append(
            RiskCheck.warn(
                "liquidity_contracts_unresolved",
                "could not resolve legs back to chain contracts; "
                "per-leg liquidity limits were not verified",
            )
        )
        return checks

    worst_spread = max((c.quote.spread_pct if c.quote else 1.0) for c in contracts)
    if worst_spread > liq.max_spread_pct:
        checks.append(
            RiskCheck.block(
                "bid_ask_spread",
                f"widest leg spread {worst_spread:.1%} exceeds the maximum {liq.max_spread_pct:.1%}",
                observed=worst_spread,
                limit=liq.max_spread_pct,
            )
        )
    else:
        checks.append(
            RiskCheck.ok(
                "bid_ask_spread",
                f"widest leg spread {worst_spread:.1%}",
                observed=worst_spread,
                limit=liq.max_spread_pct,
            )
        )

    min_oi = min(c.open_interest for c in contracts)
    if min_oi < liq.min_open_interest:
        checks.append(
            RiskCheck.block(
                "open_interest",
                f"thinnest leg has {min_oi} open interest, below the minimum {liq.min_open_interest}",
                observed=float(min_oi),
                limit=float(liq.min_open_interest),
            )
        )
    else:
        checks.append(
            RiskCheck.ok(
                "open_interest",
                f"thinnest leg open interest {min_oi}",
                observed=float(min_oi),
                limit=float(liq.min_open_interest),
            )
        )

    min_vol = min(c.volume for c in contracts)
    if min_vol < liq.min_volume:
        checks.append(
            RiskCheck.warn(
                "volume",
                f"thinnest leg traded {min_vol} contracts today, below the target {liq.min_volume}",
                observed=float(min_vol),
                limit=float(liq.min_volume),
            )
        )
    else:
        checks.append(
            RiskCheck.ok(
                "volume",
                f"thinnest leg volume {min_vol}",
                observed=float(min_vol),
                limit=float(liq.min_volume),
            )
        )

    min_bid = min((c.quote.bid if c.quote else 0.0) for c in contracts)
    if min_bid < liq.min_bid:
        checks.append(
            RiskCheck.block(
                "minimum_bid",
                f"a leg bids {min_bid:.2f}, below the minimum {liq.min_bid:.2f} — "
                f"this position could not be exited",
                observed=min_bid,
                limit=liq.min_bid,
            )
        )
    else:
        checks.append(
            RiskCheck.ok(
                "minimum_bid", f"lowest leg bid {min_bid:.2f}", observed=min_bid, limit=liq.min_bid
            )
        )

    return checks


def max_contracts_by_open_interest(
    candidate: StrategyCandidate, market_state: MarketState, cfg: RiskConfig
) -> int | None:
    """Largest size that keeps every leg within a fraction of its open interest."""
    contracts = _resolve_contracts(candidate, market_state)
    if not contracts:
        return None
    fraction = cfg.liquidity.max_size_vs_open_interest
    if fraction <= 0:
        return 0
    return max(0, int(min(c.open_interest for c in contracts) * fraction))


def _resolve_contracts(
    candidate: StrategyCandidate, market_state: MarketState
) -> list[OptionContract]:
    """Map the candidate's legs back to the chain contracts they came from."""
    if market_state.chain is None:
        return []
    by_symbol = {c.symbol: c for c in market_state.chain.contracts}
    out = [by_symbol[leg.symbol] for leg in candidate.legs if leg.symbol in by_symbol]
    return out if len(out) == len(candidate.legs) else []


__all__ = ["evaluate", "max_contracts_by_open_interest"]
