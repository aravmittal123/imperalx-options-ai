"""Positions & P&L: what the paper session is actually holding.

Everything here is read from the persisted session state, not recomputed. If the
session has never run against this feature store the page says so rather than
inventing an empty portfolio that looks like a flat account.
"""

from __future__ import annotations

from typing import Any

import streamlit as st

from components.theme import money, num, pct, signed_money
from components.widgets import caveat, metric_row, positions_table, synthetic_banner
from context import DashboardContext
from imperalx.errors import ImperalXError
from imperalx.portfolio.positions import Position


def render(ctx: DashboardContext) -> None:
    st.header("Positions & P&L")
    synthetic_banner(ctx.is_synthetic)

    state = ctx.session_state()
    history = ctx.equity_history()
    positions = _rehydrate(ctx.open_positions())
    closed = ctx.closed_trades()

    if not state.get("session_id") and not history and not positions and not closed:
        st.info(
            "**No paper session has run against this feature store.** "
            "Start one with `imperalx paper session --cycles 5`, or run "
            "`imperalx backtest` to populate the trade journal."
        )
        caveat(
            "This page deliberately shows nothing rather than a zeroed account: "
            "an empty portfolio and an absent one are different facts."
        )
        return

    _headline(history, positions, closed)

    st.divider()
    st.subheader("Equity curve")
    _equity(history)

    st.divider()
    st.subheader(f"Open positions ({len(positions)})")
    positions_table([p.to_dict() for p in positions])
    if positions:
        _greeks(positions)
        with st.expander("Legs"):
            _legs(positions)
        caveat(
            "Marks come from the last cycle, not from live quotes: this page "
            "does not call the market data provider for open positions."
        )

    st.divider()
    st.subheader(f"Closed trades ({len(closed)})")
    _closed(closed)


# ---------------------------------------------------------------------------


def _rehydrate(states: list[dict[str, Any]]) -> list[Position]:
    out: list[Position] = []
    for state in states:
        try:
            out.append(Position.from_state(state))
        except (ImperalXError, KeyError, TypeError, ValueError) as exc:
            st.warning(f"A persisted position could not be read: {exc}")
    return out


def _headline(
    history: list[dict[str, Any]],
    positions: list[Position],
    closed: list[dict[str, Any]],
) -> None:
    latest = history[-1] if history else {}
    realized = sum(float(t.get("pnl") or 0.0) for t in closed)
    unrealized = sum(p.unrealized_pnl for p in positions)

    metric_row(
        [
            ("Equity", money(latest.get("equity"))),
            ("Cash", money(latest.get("cash"))),
            ("Gross exposure", money(latest.get("gross_exposure"))),
            ("Drawdown", pct(latest.get("drawdown"))),
            ("Open", str(len(positions))),
        ],
        help_texts={
            "Gross exposure": "Total capital at risk across open structures.",
            "Drawdown": "From the peak equity the session has recorded.",
        },
    )
    st.markdown(
        f"Realized {signed_money(realized)}  ·  unrealized {signed_money(unrealized)}  ·  "
        f"total {signed_money(realized + unrealized)}"
    )
    if not history:
        caveat("No equity observations recorded yet — figures above come from the journal only.")


def _equity(history: list[dict[str, Any]]) -> None:
    if len(history) < 2:
        st.caption(
            "At least two cycles are needed before there is a curve to draw. "
            f"Recorded so far: {len(history)}."
        )
        return

    import pandas as pd

    frame = pd.DataFrame(history)
    frame["timestamp"] = pd.to_datetime(frame["timestamp"])
    frame = frame.set_index("timestamp")

    st.line_chart(frame[["equity"]], height=280)
    columns = st.columns(2)
    with columns[0]:
        st.caption("Drawdown")
        st.area_chart(frame[["drawdown"]], height=160)
    with columns[1]:
        st.caption("Gross exposure")
        st.area_chart(frame[["gross_exposure"]], height=160)

    first, last = history[0], history[-1]
    change = float(last["equity"]) - float(first["equity"])
    st.caption(
        f"{len(history)} observations  ·  {first['timestamp'][:10]} → {last['timestamp'][:10]}  ·  "
        f"change {money(change)}"
    )
    caveat(
        "One observation per cycle, taken after exits and entries settle. This is "
        "not a daily mark-to-market series and should not be read as one."
    )


def _greeks(positions: list[Position]) -> None:
    from imperalx.execution.lifecycle import portfolio_greeks

    greeks = portfolio_greeks(positions)
    st.caption("Net portfolio Greeks")
    metric_row(
        [
            ("Delta", num(greeks.get("delta"))),
            ("Vega", num(greeks.get("vega"))),
            ("Theta", num(greeks.get("theta"))),
        ]
    )
    if any(greeks.get(k) is None for k in ("delta", "vega", "theta")):
        caveat(
            "A Greek shows as — when at least one position lacks it. The net of a "
            "partial set would be a smaller number that looks complete."
        )


def _legs(positions: list[Position]) -> None:
    import pandas as pd

    rows = [
        {
            "Position": p.position_id[:8],
            "Symbol": p.symbol,
            "Strategy": p.strategy,
            "Leg": leg.symbol,
            "Side": str(leg.side),
            "Right": str(leg.right),
            "Strike": leg.strike,
            "Qty": leg.quantity,
            "Expiry": leg.expiration.isoformat(),
        }
        for p in positions
        for leg in p.legs
    ]
    st.dataframe(pd.DataFrame(rows), width="stretch", hide_index=True)


def _closed(closed: list[dict[str, Any]]) -> None:
    if not closed:
        st.caption("No closed trades yet.")
        return

    import pandas as pd

    frame = pd.DataFrame(closed)
    columns = [
        c
        for c in (
            "symbol",
            "strategy",
            "regime_label",
            "entry_time",
            "exit_time",
            "contracts",
            "entry_cost",
            "exit_value",
            "fees",
            "pnl",
            "exit_reason",
        )
        if c in frame.columns
    ]
    st.dataframe(
        frame[columns].sort_values("exit_time", ascending=False),
        width="stretch",
        hide_index=True,
    )

    pnls = [float(t["pnl"]) for t in closed if t.get("pnl") is not None]
    wins = [p for p in pnls if p > 0]
    st.caption(
        f"{len(pnls)} trades  ·  {len(wins)} winners  ·  "
        f"win rate {pct(len(wins) / len(pnls)) if pnls else '—'}  ·  "
        f"total {money(sum(pnls))}"
    )
    if len(pnls) < 30:
        caveat(
            f"{len(pnls)} trades is far too small a sample to distinguish skill "
            "from noise. Treat the win rate as a description of what happened, "
            "not as an estimate of what will."
        )
