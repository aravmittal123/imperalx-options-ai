"""Harness script: render the session-driven pages against a populated store.

`_render_all.py` covers the research views, which need only a pipeline run. This
one first runs a real paper session — so open positions, an equity curve and a
trade journal all exist — and then renders the pages that read them. Without it,
Positions and Performance would only ever be tested in their empty state, which
is the state least likely to break.

The store path arrives via `FEATURE_STORE`, set by the test.
"""

from __future__ import annotations

import sys
from datetime import UTC, date, datetime, timedelta
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
for entry in (REPO_ROOT / "src", REPO_ROOT / "dashboard"):
    if str(entry) not in sys.path:
        sys.path.insert(0, str(entry))

import streamlit as st  # noqa: E402

from context import build_context  # noqa: E402
from imperalx.config import Secrets, load_config  # noqa: E402
from imperalx.data.base import build_provider  # noqa: E402
from imperalx.data.feature_store import FeatureStore  # noqa: E402
from imperalx.execution.session import PaperTradingSession  # noqa: E402
from imperalx.execution.simulator import PaperSimulatorExecutionProvider  # noqa: E402
from pages import audit, overview, performance, positions  # noqa: E402

SYMBOLS = ["SPY", "QQQ", "AAPL", "AMZN", "META"]
START = date(2025, 1, 20)
CYCLES = 6


def _asof(day: date) -> datetime:
    return datetime.combine(day, datetime.min.time().replace(hour=16), tzinfo=UTC)


config = load_config("backtest", overrides={"execution": {"limit_price_rule": "marketable"}})
provider = build_provider(config)
broker = PaperSimulatorExecutionProvider(
    config, Secrets(alpaca_paper=True), starting_equity=100_000.0
)
store = FeatureStore(config.runtime.feature_store)

session = PaperTradingSession(
    config,
    provider,
    broker,
    feature_store=store,
    secrets=Secrets(alpaca_paper=True),
    dry_run=False,
)

for index in range(CYCLES):
    asof = _asof(START + timedelta(days=7 * index))
    broker.set_clock(asof)
    for symbol in SYMBOLS:
        try:
            broker.set_chain(provider.get_option_chain(symbol, asof))
        except Exception:  # noqa: BLE001 - a missing chain is a valid condition here
            continue
    session.cycle(SYMBOLS, asof)

store.close()

st.write(f"open_positions: {len(session.portfolio.open_positions)}")
st.write(f"closed_positions: {len(session.portfolio.closed)}")
st.write(f"equity_points: {len(session.portfolio.equity_curve)}")

ctx = build_context("backtest", "SPY", _asof(START + timedelta(days=7 * CYCLES)), 100_000.0)
st.write(f"restored_positions: {len(ctx.open_positions())}")
st.write(f"restored_equity_points: {len(ctx.equity_history())}")

for module in (overview, positions, performance, audit):
    module.render(ctx)
