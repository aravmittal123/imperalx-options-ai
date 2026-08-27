"""Overview: what the system decided, and the account it decided against."""

from __future__ import annotations

import streamlit as st

from components.theme import money, num, signed_money
from components.widgets import (
    caveat,
    metric_row,
    outcome_header,
    regime_panel,
    synthetic_banner,
)
from context import DashboardContext


def render(ctx: DashboardContext) -> None:
    st.header("Overview")
    synthetic_banner(ctx.is_synthetic)

    if ctx.result is None:
        st.error(f"The pipeline could not run for {ctx.symbol}: {ctx.error}")
        return

    result = ctx.result
    outcome_header(ctx.outcome)

    selected = result.selection.selected if result.selection else None
    metric_row(
        [
            ("Symbol", result.symbol),
            ("Candidates", str(len(result.candidates))),
            ("Selected", selected.strategy if selected else "—"),
            ("Score", num(selected.score, 3) if selected else "—"),
            ("Contracts", str(result.approved.contracts if result.approved else 0)),
        ],
        help_texts={
            "Candidates": "Structures the strategy modules proposed for this market state.",
            "Contracts": "Size the risk engine authorised. Zero on a veto, by construction.",
        },
    )

    if result.market_state is not None:
        st.divider()
        regime_panel(result.market_state.regime)

    if result.selection is not None and result.selection.reasons:
        st.divider()
        st.subheader("Why")
        for reason in result.selection.reasons:
            st.markdown(f"- {reason}")

    if result.risk_decision is not None:
        st.divider()
        st.subheader("Risk verdict")
        st.code(result.risk_decision.explain(), language=None)
        caveat("The full check list is on the Risk Gate page.")

    _account(ctx)

    if result.errors:
        st.divider()
        st.subheader("Issues during the run")
        for err in result.errors:
            st.markdown(f"- `{err}`")
        caveat(
            "Stages that could not complete are reported rather than filled in. "
            "A missing measurement is never substituted with a default."
        )


def _account(ctx: DashboardContext) -> None:
    """The persisted paper account, if a session has ever run against this store."""
    state = ctx.session_state()
    if not state.get("session_id"):
        return

    st.divider()
    st.subheader("Paper session")

    positions = ctx.open_positions()
    closed = ctx.closed_trades()
    realized = sum(float(t.get("pnl") or 0.0) for t in closed)
    history = ctx.equity_history()
    equity = history[-1]["equity"] if history else None

    metric_row(
        [
            ("Session", str(state["session_id"])),
            ("Equity", money(equity)),
            ("Open positions", str(len(positions))),
            ("Closed trades", str(len(closed))),
            ("Realized P&L", money(realized)),
        ]
    )
    st.markdown(f"Realized P&L to date: {signed_money(realized)}")
    if state.get("last_cycle"):
        caveat(f"last cycle {state['last_cycle']}")
    caveat("Positions and P&L are on the Positions page.")
