"""Harness script: render every dashboard page against one real context.

Run by `test_dashboard.py` through Streamlit's `AppTest`. It is a script rather
than a test function because `AppTest` executes files, and because rendering all
eight views in one pass is the cheapest way to catch a page that references a
field the pipeline no longer produces.

Leading underscore so pytest does not collect it as a test module.
"""

from __future__ import annotations

import sys
from datetime import UTC, date, datetime
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
for entry in (REPO_ROOT / "src", REPO_ROOT / "dashboard"):
    if str(entry) not in sys.path:
        sys.path.insert(0, str(entry))

import streamlit as st  # noqa: E402

from context import build_context  # noqa: E402
from pages import (  # noqa: E402
    audit,
    candidates,
    decision,
    market,
    overview,
    performance,
    positions,
    risk,
)

ASOF = datetime.combine(date(2025, 1, 20), datetime.min.time().replace(hour=16), tzinfo=UTC)

ctx = build_context("backtest", "SPY", ASOF, 100_000.0)

st.write(f"outcome: {ctx.outcome}")
st.write(f"pipeline error: {ctx.error or 'none'}")

for module in (overview, market, candidates, decision, risk, positions, performance, audit):
    module.render(ctx)
