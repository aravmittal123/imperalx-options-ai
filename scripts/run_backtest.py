#!/usr/bin/env python3
"""Run a backtest and write the report set.

A thin wrapper around `imperalx backtest` for people who prefer a script.

    python scripts/run_backtest.py --symbols SPY,QQQ,AAPL --start 2024-01-02 --end 2025-06-30
"""

from __future__ import annotations

import argparse
import sys
from datetime import date
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from imperalx.backtesting.engine import BacktestEngine  # noqa: E402
from imperalx.backtesting.reports import write_all  # noqa: E402
from imperalx.config import load_config  # noqa: E402
from imperalx.data.base import build_provider  # noqa: E402
from imperalx.data.feature_store import FeatureStore  # noqa: E402
from imperalx.logging import configure_logging  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--env", default="backtest")
    parser.add_argument("--symbols", default="")
    parser.add_argument("--start", default="")
    parser.add_argument("--end", default="")
    parser.add_argument("--every", type=int, default=3, help="Decide every N trading days.")
    parser.add_argument("--output", default="")
    args = parser.parse_args()

    configure_logging("WARNING", force=True)
    config = load_config(args.env)
    symbols = [s.strip().upper() for s in args.symbols.split(",") if s.strip()] or list(
        config.universe.symbols
    )
    output = Path(args.output) if args.output else config.runtime.artifact_dir / "backtest"

    store = FeatureStore(config.runtime.feature_store)
    store.clear()  # never let the historical-performance term read its own results

    engine = BacktestEngine(config, build_provider(config), feature_store=store)
    result = engine.run(
        symbols,
        date.fromisoformat(args.start) if args.start else None,
        date.fromisoformat(args.end) if args.end else None,
        decision_frequency_days=args.every,
        progress=True,
    )

    written = write_all(result, output, synthetic=config.data.provider == "fixture")
    metrics = result.metrics()

    print(f"\n{result.days_simulated} trading days, {metrics.trades} trades")
    print(f"decisions: {result.decision_counts()}")
    print(f"P&L: ${metrics.total_pnl:,.2f}   max drawdown: {metrics.max_drawdown:.2%}")
    print("\nreports:")
    for name, path in written.items():
        print(f"  {name}: {path}")
    if config.data.provider == "fixture":
        print(
            "\nNOTE: synthetic data. These numbers show the machinery works, "
            "not that any strategy has edge."
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
