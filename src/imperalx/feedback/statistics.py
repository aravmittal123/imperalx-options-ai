"""Aggregate research statistics over the trade journal.

Answers the questions a research meeting actually asks:

* Which strategy performed best under which regime?
* Is our expected-move forecast biased high or low?
* Does a higher strategy score actually predict a better outcome?

That last one is the most important and the most often skipped: if score does
not correlate with outcome, the scorer is decorative, and every threshold built
on it is arbitrary. :func:`score_calibration` measures it directly.

Every function reports sample sizes alongside its result, and refuses to report
a statistic the sample cannot support.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

from imperalx.data.feature_store import FeatureStore
from imperalx.feedback.trade_journal import JournalEntry

MIN_SAMPLE_FOR_CLAIM = 15


def by_strategy_and_regime(store: FeatureStore, strategies: Sequence[str]) -> dict[str, Any]:
    """The §44 table: performance for each strategy in each regime."""
    out: dict[str, Any] = {}
    for strategy in strategies:
        breakdown = store.regime_breakdown(strategy)
        overall = store.strategy_stats(strategy)
        out[strategy] = {
            "overall": overall,
            "by_regime": breakdown,
            "reliable": overall["trades"] >= MIN_SAMPLE_FOR_CLAIM,
            "note": (
                None
                if overall["trades"] >= MIN_SAMPLE_FOR_CLAIM
                else f"only {overall['trades']} trades — not enough to claim anything"
            ),
        }
    return out


def best_strategy_for_regime(
    store: FeatureStore, strategies: Sequence[str], regime_label: str
) -> dict[str, Any]:
    """Which strategy has historically done best in this regime.

    Returns the ranking *and* whether the sample supports acting on it. A
    ranking over three trades per strategy is noise wearing a table's clothes.
    """
    rows = []
    for strategy in strategies:
        stats = store.strategy_stats(strategy, regime_label)
        if stats["trades"] == 0:
            continue
        rows.append({"strategy": strategy, **stats})
    rows.sort(key=lambda r: (-float(r["avg_pnl"]), -float(r["win_rate"])))
    total = sum(int(r["trades"]) for r in rows)
    return {
        "regime": regime_label,
        "ranking": rows,
        "total_trades": total,
        "actionable": total >= MIN_SAMPLE_FOR_CLAIM * 2 and len(rows) >= 2,
        "note": (
            "sufficient sample to compare"
            if total >= MIN_SAMPLE_FOR_CLAIM * 2
            else f"only {total} trades across all strategies in this regime — "
            f"treat the ranking as a hypothesis, not a finding"
        ),
    }


def forecast_calibration(entries: Sequence[JournalEntry]) -> dict[str, Any]:
    """Is the expected-move forecast biased?

    Positive mean error means the underlying moved *more* than forecast — the
    system is systematically underestimating movement, which would make long
    premium look worse than it is and short premium look better.
    """
    errors = [e.move_forecast_error for e in entries if e.move_forecast_error is not None]
    if len(errors) < MIN_SAMPLE_FOR_CLAIM:
        return {
            "sample": len(errors),
            "actionable": False,
            "note": f"need at least {MIN_SAMPLE_FOR_CLAIM} paired forecasts",
        }
    mean = sum(errors) / len(errors)
    over = sum(1 for e in errors if e > 0)
    return {
        "sample": len(errors),
        "mean_error": round(mean, 5),
        "share_underestimated": round(over / len(errors), 4),
        "direction": (
            "underestimating movement"
            if mean > 0.005
            else "overestimating movement"
            if mean < -0.005
            else "roughly unbiased"
        ),
        "actionable": True,
    }


def score_calibration(entries: Sequence[JournalEntry], buckets: int = 3) -> dict[str, Any]:
    """Does a higher strategy score actually predict a better outcome?

    Splits trades into score buckets and compares average P&L. If the buckets do
    not separate, the scorer is not doing its job and ``min_strategy_score`` is
    an arbitrary cutoff — which is worth knowing before tuning it further.
    """
    scored = sorted((e for e in entries if e.strategy_score > 0), key=lambda e: e.strategy_score)
    if len(scored) < MIN_SAMPLE_FOR_CLAIM:
        return {
            "sample": len(scored),
            "actionable": False,
            "note": f"need at least {MIN_SAMPLE_FOR_CLAIM} scored trades",
        }

    size = max(1, len(scored) // buckets)
    groups: list[dict[str, Any]] = []
    for i in range(buckets):
        chunk = scored[i * size : (i + 1) * size] if i < buckets - 1 else scored[i * size :]
        if not chunk:
            continue
        pnls = [e.pnl for e in chunk]
        groups.append(
            {
                "bucket": i + 1,
                "score_range": [
                    round(chunk[0].strategy_score, 3),
                    round(chunk[-1].strategy_score, 3),
                ],
                "trades": len(chunk),
                "average_pnl": round(sum(pnls) / len(pnls), 2),
                "win_rate": round(sum(1 for p in pnls if p > 0) / len(pnls), 4),
            }
        )

    monotone = all(
        groups[i]["average_pnl"] <= groups[i + 1]["average_pnl"] for i in range(len(groups) - 1)
    )
    return {
        "sample": len(scored),
        "buckets": groups,
        "monotone": monotone,
        "actionable": True,
        "verdict": (
            "higher scores produced better outcomes in this sample"
            if monotone
            else "score did not order outcomes — the scorer may not be adding value, "
            "or the sample is too small to tell"
        ),
    }


def summarize(
    store: FeatureStore, entries: Sequence[JournalEntry], strategies: Sequence[str]
) -> dict[str, Any]:
    """The full research summary shown by ``imperalx research stats``."""
    return {
        "strategies": by_strategy_and_regime(store, strategies),
        "forecast_calibration": forecast_calibration(entries),
        "score_calibration": score_calibration(entries),
        "reminder": (
            "Nothing here promotes a strategy automatically. Findings become "
            "config or code changes only through a reviewed pull request (spec §47)."
        ),
    }


__all__ = [
    "MIN_SAMPLE_FOR_CLAIM",
    "best_strategy_for_regime",
    "by_strategy_and_regime",
    "forecast_calibration",
    "score_calibration",
    "summarize",
]
