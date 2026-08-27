#!/usr/bin/env python3
"""End-to-end smoke test — no credentials, no network.

Exercises the whole system on synthetic data and asserts that all three
decision outcomes are reachable:

    APPROVED   the risk engine let a trade through
    VETOED     the risk engine refused one the selector chose
    NO_TRADE   nothing met the bar and the system declined

The last two are the point. A system that only ever produces approvals is not
selecting.

    python scripts/smoke_test.py
"""

from __future__ import annotations

import sys
from collections import Counter
from datetime import UTC, date, datetime, timedelta
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from imperalx.config import load_config  # noqa: E402
from imperalx.data.base import build_provider  # noqa: E402
from imperalx.data.feature_store import FeatureStore  # noqa: E402
from imperalx.data.schemas import PortfolioState  # noqa: E402
from imperalx.logging import configure_logging  # noqa: E402
from imperalx.pipeline import ResearchPipeline  # noqa: E402

SYMBOLS = ["SPY", "QQQ", "AAPL", "MSFT", "NVDA", "AMZN", "META", "GOOGL", "TSLA"]


def main() -> int:
    configure_logging("ERROR", force=True)
    config = load_config("backtest")
    provider = build_provider(config)
    store = FeatureStore.in_memory()
    pipeline = ResearchPipeline(config, provider, feature_store=store)

    print("ImperalX smoke test — synthetic data, no credentials required\n")

    outcomes: Counter[str] = Counter()
    examples: dict[str, str] = {}
    day = date(2025, 1, 6)

    while day < date(2025, 7, 1):
        asof = datetime.combine(day, datetime.min.time().replace(hour=16), tzinfo=UTC)
        for symbol in SYMBOLS:
            portfolio = PortfolioState(
                asof=asof,
                equity=100_000.0,
                cash=100_000.0,
                peak_equity=100_000.0,
                start_of_day_equity=100_000.0,
            )
            result = pipeline.run(symbol, asof, portfolio)
            outcomes[result.outcome] += 1
            if result.outcome not in examples:
                if result.outcome == "approved" and result.approved:
                    examples[result.outcome] = (
                        f"{symbol} {day}: {result.approved.strategy} "
                        f"x{result.approved.contracts}, score {result.approved.score:.3f}"
                    )
                elif result.outcome == "vetoed" and result.risk_decision:
                    examples[result.outcome] = f"{symbol} {day}: {result.risk_decision.reasons[0]}"
                elif result.outcome == "no_trade" and result.selection:
                    examples[result.outcome] = f"{symbol} {day}: {result.selection.reasons[0]}"
        day += timedelta(days=7)

    total = sum(outcomes.values())
    print(f"{total} decisions across {len(SYMBOLS)} symbols\n")
    for outcome, count in outcomes.most_common():
        print(f"  {outcome:<10} {count:>5}  ({count / total:.1%})")
        if outcome in examples:
            print(f"             example: {examples[outcome]}")

    print()
    failures: list[str] = []
    for required in ("approved", "no_trade", "vetoed"):
        if outcomes.get(required, 0) == 0:
            failures.append(f"the system never produced a '{required}' outcome")
    if outcomes.get("error", 0) > total * 0.02:
        failures.append(f"{outcomes['error']} runs errored")

    if failures:
        print("SMOKE TEST FAILED")
        for failure in failures:
            print(f"  - {failure}")
        return 1

    print("SMOKE TEST PASSED — all three decision paths are reachable.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
