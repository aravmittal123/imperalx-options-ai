"""ImperalX dashboard (spec §32).

Eight views, composed from ``components/`` (rendering) and ``pages/`` (views).
The entrypoint does three things and nothing else: put the package on the path,
collect the sidebar inputs, and dispatch.

One rule governs the whole application, and it is worth stating where a reader
will see it first: **the dashboard cannot place a trade and cannot bypass the
risk engine.** It holds no execution provider, no order builder and no control
that submits anything. It reads the same pipeline everything else reads and
displays what came back. A veto shown here is a veto that already happened.

Run with:  imperalx dashboard    (or: streamlit run dashboard/app.py)
"""

from __future__ import annotations

import sys
from collections.abc import Callable
from datetime import UTC, date, datetime
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
DASHBOARD_ROOT = Path(__file__).resolve().parent
for entry in (REPO_ROOT / "src", DASHBOARD_ROOT):
    if str(entry) not in sys.path:
        sys.path.insert(0, str(entry))

import streamlit as st  # noqa: E402

from context import build_context  # noqa: E402
from imperalx.errors import ImperalXError  # noqa: E402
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

st.set_page_config(page_title="ImperalX", page_icon="◆", layout="wide")

# (title, url path, module). Declared explicitly rather than discovered: passing
# this list to `st.navigation` is also what stops Streamlit from treating
# `dashboard/pages/` as an auto-discovered multipage app and rendering a second
# navigation menu built from the module filenames.
VIEWS = [
    ("Overview", "overview", overview),
    ("Current Market", "market", market),
    ("Strategy Candidates", "candidates", candidates),
    ("AI Decision", "decision", decision),
    ("Risk Gate", "risk", risk),
    ("Positions & P&L", "positions", positions),
    ("Performance", "performance", performance),
    ("Trade Audit", "audit", audit),
]

ICONS = {
    "Overview": ":material/dashboard:",
    "Current Market": ":material/show_chart:",
    "Strategy Candidates": ":material/explore:",
    "AI Decision": ":material/smart_toy:",
    "Risk Gate": ":material/gpp_maybe:",
    "Positions & P&L": ":material/account_balance_wallet:",
    "Performance": ":material/insights:",
    "Trade Audit": ":material/receipt_long:",
}


def _sidebar() -> tuple[str, str, datetime, float]:
    st.sidebar.title("◆ ImperalX")
    st.sidebar.caption("Regime-aware, risk-gated options research")

    env = st.sidebar.selectbox("Environment", ["backtest", "default", "paper"], index=0)

    try:
        config, _provider, _store, _pipeline = _peek(env)
    except ImperalXError as exc:
        st.sidebar.error(str(exc))
        st.error(f"Configuration error: {exc}")
        st.stop()

    st.sidebar.success(f"PAPER MODE — execution.mode = `{config.execution.mode}`")
    st.sidebar.caption(
        "Live trading is not implemented in this build, and this dashboard has "
        "no execution provider to reach a broker with."
    )

    st.sidebar.divider()
    symbol = st.sidebar.selectbox("Symbol", list(config.universe.symbols))
    asof_date = st.sidebar.date_input("As of", value=date(2025, 1, 20))
    equity = st.sidebar.number_input(
        "Account equity",
        value=float(config.backtest.initial_equity),
        step=10_000.0,
        min_value=1_000.0,
        help="Used to size the hypothetical trade the risk engine evaluates.",
    )

    asof = datetime.combine(asof_date, datetime.min.time().replace(hour=16), tzinfo=UTC)
    return env, symbol, asof, float(equity)


@st.cache_resource(show_spinner=False)
def _peek(env: str):  # type: ignore[no-untyped-def]
    from context import bootstrap

    return bootstrap(env)


env, symbol, asof, equity = _sidebar()

with st.spinner(f"Running the pipeline for {symbol}…"):
    ctx = build_context(env, symbol, asof, equity)

if ctx.error:
    st.sidebar.warning("The pipeline did not complete for this symbol and date.")

st.sidebar.divider()


def _view(module: Any, context: Any) -> Callable[[], None]:
    """Bind a page module to the run's context.

    A closure over the loop variable would leave every page rendering the last
    module in the list — the classic late-binding trap, and one that would look
    like a routing bug rather than a scoping one.
    """

    def run() -> None:
        module.render(context)

    return run


navigation = st.navigation(
    [
        st.Page(_view(module, ctx), title=title, url_path=path, icon=ICONS.get(title))
        for title, path, module in VIEWS
    ]
)
navigation.run()

st.sidebar.divider()
st.sidebar.caption(
    "Read-only. This dashboard cannot submit an order and cannot bypass the risk engine."
)
st.sidebar.caption(f"provider `{ctx.provider.name}`  ·  env `{ctx.env}`")
