"""Liquidity scoring.

Liquidity is the constraint that most often turns a theoretically good options
trade into a bad one.  A structure that shows a 2.5:1 reward/risk on mid prices
can be break-even after crossing four wide spreads, and it may be impossible to
exit at all.

This module produces a **0..1 score** per contract and per structure, built from
four normalised components with configurable weights:

* **spread** — relative bid/ask width, the dominant term
* **open interest** — is there an existing market to trade against
* **volume** — is it trading *today*
* **depth** — displayed size at the inside market

Two separate things happen with the score, and keeping them separate matters:
this module *measures*; the risk engine *decides*.  Nothing here rejects a
trade.  A structure that scores 0.2 is still returned, clearly labelled, so the
audit log records that the system saw it and the risk gate is what refused it.
"""

from __future__ import annotations

import math
from collections.abc import Sequence

from imperalx.config import LiquidityConfig
from imperalx.data.schemas import LiquidityMetrics, OptionContract


def _spread_component(spread_pct: float, max_spread_pct: float) -> float:
    """1.0 at a zero spread, 0.0 at twice the configured maximum.

    Exponential rather than linear: the difference between a 1% and a 3% spread
    matters far more than the difference between 20% and 22%.
    """
    if max_spread_pct <= 0:
        return 0.0
    ratio = spread_pct / max_spread_pct
    return float(max(0.0, min(1.0, math.exp(-1.2 * ratio))))


def _log_component(value: float, target: float) -> float:
    """Saturating log score: 0 at zero, ~0.5 at target, ->1.0 well above it."""
    if target <= 0:
        return 0.0
    if value <= 0:
        return 0.0
    return float(min(1.0, math.log1p(value) / math.log1p(target * 8.0)))


def _depth_component(bid_size: int, ask_size: int) -> float:
    depth = min(bid_size, ask_size)
    return _log_component(float(depth), 25.0)


def score_contract(contract: OptionContract, cfg: LiquidityConfig) -> LiquidityMetrics:
    """Score one contract. Unquoted contracts score exactly 0.0."""
    q = contract.quote
    notes: list[str] = []

    if q is None or not q.is_tradeable:
        return LiquidityMetrics(
            score=0.0,
            worst_spread_pct=1.0,
            min_open_interest=contract.open_interest,
            min_volume=contract.volume,
            min_bid=0.0,
            notes=("no two-sided quote",),
        )

    if q.bid < cfg.min_bid:
        notes.append(f"bid {q.bid:.2f} below minimum {cfg.min_bid:.2f}")
    if contract.open_interest < cfg.min_open_interest:
        notes.append(
            f"open interest {contract.open_interest} below minimum {cfg.min_open_interest}"
        )
    if contract.volume < cfg.min_volume:
        notes.append(f"volume {contract.volume} below minimum {cfg.min_volume}")
    if q.spread_pct > cfg.max_spread_pct:
        notes.append(f"spread {q.spread_pct:.1%} above maximum {cfg.max_spread_pct:.1%}")
    if q.spread > cfg.max_spread_abs:
        notes.append(f"absolute spread {q.spread:.2f} above maximum {cfg.max_spread_abs:.2f}")

    w = cfg.weights
    score = (
        w.spread * _spread_component(q.spread_pct, cfg.max_spread_pct)
        + w.open_interest
        * _log_component(float(contract.open_interest), float(cfg.min_open_interest))
        + w.volume * _log_component(float(contract.volume), float(cfg.min_volume))
        + w.depth * _depth_component(q.bid_size, q.ask_size)
    )

    # A sub-minimum bid is disqualifying in practice: you cannot exit a contract
    # that has no bid, whatever its other statistics look like.
    if q.bid < cfg.min_bid:
        score *= 0.25

    return LiquidityMetrics(
        score=round(float(min(1.0, max(0.0, score))), 4),
        worst_spread_pct=round(q.spread_pct, 4),
        min_open_interest=contract.open_interest,
        min_volume=contract.volume,
        min_bid=q.bid,
        notes=tuple(notes),
    )


def score_structure(contracts: Sequence[OptionContract], cfg: LiquidityConfig) -> LiquidityMetrics:
    """Score a multi-leg structure.

    The structure score is the **minimum** leg score, not the average: a
    four-leg condor with three perfect legs and one untradeable one is an
    untradeable condor.  Averaging here would let a bad leg hide.
    """
    if not contracts:
        return LiquidityMetrics(
            score=0.0,
            worst_spread_pct=1.0,
            min_open_interest=0,
            min_volume=0,
            min_bid=0.0,
            notes=("structure has no legs",),
        )

    per_leg = [score_contract(c, cfg) for c in contracts]
    worst = min(per_leg, key=lambda m: m.score)
    notes: list[str] = []
    for contract, metrics in zip(contracts, per_leg, strict=True):
        for note in metrics.notes:
            notes.append(f"{contract.symbol}: {note}")

    # A many-legged structure is genuinely harder to fill than a single option.
    leg_penalty = 1.0 - 0.05 * max(0, len(contracts) - 1)

    return LiquidityMetrics(
        score=round(float(max(0.0, worst.score * leg_penalty)), 4),
        worst_spread_pct=max(m.worst_spread_pct for m in per_leg),
        min_open_interest=min(m.min_open_interest for m in per_leg),
        min_volume=min(m.min_volume for m in per_leg),
        min_bid=min(m.min_bid for m in per_leg),
        notes=tuple(notes),
    )


def filter_liquid(
    contracts: Sequence[OptionContract], cfg: LiquidityConfig, min_score: float = 0.0
) -> list[OptionContract]:
    """Pre-filter for candidate generation.

    Default ``min_score=0.0`` keeps everything with a two-sided quote — strategy
    plugins should generate freely and let the risk engine be the gate.  Pass a
    higher threshold only to keep candidate counts manageable.
    """
    return [c for c in contracts if score_contract(c, cfg).score > min_score]


def max_size_for(contract: OptionContract, max_fraction_of_oi: float) -> int:
    """Largest contract count that stays within a fraction of open interest.

    Prevents the position that cannot be exited — the size looks fine against
    account equity and is enormous relative to the contract's actual market.
    """
    if max_fraction_of_oi <= 0:
        return 0
    return max(0, int(contract.open_interest * max_fraction_of_oi))


def summarize(metrics: LiquidityMetrics) -> str:
    band = "good" if metrics.score >= 0.7 else "adequate" if metrics.score >= 0.45 else "poor"
    return f"{band} (score {metrics.score:.2f}, worst spread {metrics.worst_spread_pct:.1%})"


__all__ = ["filter_liquid", "max_size_for", "score_contract", "score_structure", "summarize"]
