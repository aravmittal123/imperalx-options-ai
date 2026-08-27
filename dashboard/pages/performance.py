"""Performance: results from the trade journal, sliced by strategy and regime.

This is the page ImperalX exists to produce. The question is not "did it make
money" — on a sample this size that is barely a question — but *which strategy
performed under which regime*, and whether the sample behind any given cell is
large enough to mean anything. Every table here carries its own sample size for
that reason.
"""

from __future__ import annotations

from typing import Any

import streamlit as st

from components.theme import money, num, pct
from components.widgets import caveat, metric_row, synthetic_banner
from context import DashboardContext
from imperalx.backtesting import metrics

#: Below this, a win rate is descriptive and nothing more.
THIN_SAMPLE = 20

DIMENSIONS = [
    ("trend", "Trend"),
    ("volatility_regime", "Volatility"),
    ("market_condition", "Market condition"),
    ("event_regime", "Event"),
]


def render(ctx: DashboardContext) -> None:
    st.header("Performance")
    synthetic_banner(ctx.is_synthetic)

    trades = ctx.closed_trades()
    if not trades:
        st.info(
            "**The trade journal is empty.** Run `imperalx backtest` to populate "
            "it, or `imperalx paper session` to accumulate live paper results."
        )
        return

    st.caption(
        f"{len(trades)} closed trades from the journal at `{ctx.config.runtime.feature_store}`."
    )

    _headline(ctx, trades)
    st.divider()
    _by_strategy(trades)
    st.divider()
    _by_regime(trades)
    st.divider()
    _strategy_by_regime(trades)


# ---------------------------------------------------------------------------


def _pnls(trades: list[dict[str, Any]]) -> list[float]:
    return [float(t["pnl"]) for t in trades if t.get("pnl") is not None]


def _headline(ctx: DashboardContext, trades: list[dict[str, Any]]) -> None:
    pnls = _pnls(trades)
    initial = float(ctx.config.backtest.initial_equity)

    equity = [initial]
    for p in pnls:
        equity.append(equity[-1] + p)

    days = _span_days(trades)
    computed = metrics.compute(
        pnls,
        equity,
        initial_equity=initial,
        days=days,
        fees=sum(float(t.get("fees") or 0.0) for t in trades),
    )

    metric_row(
        [
            ("Trades", str(computed.trades)),
            ("Total P&L", money(computed.total_pnl)),
            ("Win rate", pct(computed.win_rate)),
            ("Profit factor", num(computed.profit_factor)),
            ("Max drawdown", pct(computed.max_drawdown)),
        ],
        help_texts={
            "Profit factor": "Gross wins divided by gross losses. Above 1 is profitable.",
            "Max drawdown": "Measured on a per-trade equity path, not a daily one.",
        },
    )
    metric_row(
        [
            ("Average trade", money(computed.average_trade)),
            ("Average win", money(computed.average_win)),
            ("Average loss", money(computed.average_loss)),
            ("Best", money(computed.best_trade)),
            ("Worst", money(computed.worst_trade)),
        ]
    )

    st.caption("Equity from closed trades, in the order they closed")
    if len(equity) > 2:
        import pandas as pd

        st.line_chart(pd.DataFrame({"equity": equity}), height=240)

    for note in computed.caveats:
        caveat(note)
    caveat(
        "This curve advances one step per closed trade, so it is a sequence, not "
        "a time series. Use the Positions page for the account through time."
    )


def _span_days(trades: list[dict[str, Any]]) -> int:
    stamps = sorted(str(t.get("entry_time") or "") for t in trades if t.get("entry_time"))
    if len(stamps) < 2:
        return 1
    from datetime import datetime

    try:
        first = datetime.fromisoformat(stamps[0])
        last = datetime.fromisoformat(stamps[-1])
    except ValueError:
        return 1
    return max(1, (last - first).days)


def _group(trades: list[dict[str, Any]], key: str) -> dict[str, list[dict[str, Any]]]:
    buckets: dict[str, list[dict[str, Any]]] = {}
    for trade in trades:
        bucket = str(trade.get(key) or "unknown")
        buckets.setdefault(bucket, []).append(trade)
    return buckets


def _summary_rows(buckets: dict[str, list[dict[str, Any]]], label: str) -> list[dict[str, Any]]:
    rows = []
    for name, group in sorted(buckets.items()):
        pnls = _pnls(group)
        if not pnls:
            continue
        wins = [p for p in pnls if p > 0]
        losses = [-p for p in pnls if p < 0]
        gross_loss = sum(losses)
        rows.append(
            {
                label: name,
                "Trades": len(pnls),
                "Total P&L": round(sum(pnls), 2),
                "Avg trade": round(sum(pnls) / len(pnls), 2),
                "Win rate": round(len(wins) / len(pnls), 4),
                "Profit factor": (
                    round(sum(wins) / gross_loss, 3) if gross_loss > 0 else float("inf")
                ),
                "Worst": round(min(pnls), 2),
                "Sample": "thin" if len(pnls) < THIN_SAMPLE else "",
            }
        )
    rows.sort(key=lambda r: r["Total P&L"], reverse=True)
    return rows


def _table(rows: list[dict[str, Any]]) -> None:
    if not rows:
        st.caption("No trades in this slice.")
        return
    import pandas as pd

    st.dataframe(pd.DataFrame(rows), width="stretch", hide_index=True)


def _by_strategy(trades: list[dict[str, Any]]) -> None:
    st.subheader("By strategy")
    rows = _summary_rows(_group(trades, "strategy"), "Strategy")
    _table(rows)
    thin = [r["Strategy"] for r in rows if r["Sample"] == "thin"]
    if thin:
        caveat(
            f"{', '.join(thin)} have fewer than {THIN_SAMPLE} trades each. Their "
            "win rates and profit factors are not distinguishable from noise."
        )


def _by_regime(trades: list[dict[str, Any]]) -> None:
    st.subheader("By regime dimension")
    st.caption(
        "Sliced one dimension at a time. The full four-way label fragments the "
        "sample past the point of being readable — see the matrix below for the "
        "combined view, with its counts."
    )
    tabs = st.tabs([title for _key, title in DIMENSIONS])
    for tab, (key, title) in zip(tabs, DIMENSIONS, strict=True):
        with tab:
            _table(_summary_rows(_group(trades, key), title))


def _strategy_by_regime(trades: list[dict[str, Any]]) -> None:
    st.subheader("Strategy × regime")
    st.caption(
        "The question the platform exists to answer. Read the count alongside "
        "every number: a cell backed by three trades is an anecdote."
    )

    dimension = st.selectbox(
        "Regime dimension",
        [title for _key, title in DIMENSIONS],
        key="matrix_dimension",
    )
    key = next(k for k, title in DIMENSIONS if title == dimension)

    measure = st.radio(
        "Show",
        ["Total P&L", "Average trade", "Win rate"],
        horizontal=True,
        key="matrix_measure",
    )

    import pandas as pd

    strategies = sorted({str(t.get("strategy") or "unknown") for t in trades})
    buckets = sorted({str(t.get(key) or "unknown") for t in trades})

    values: list[dict[str, Any]] = []
    counts: list[dict[str, Any]] = []
    for strategy in strategies:
        value_row: dict[str, Any] = {"Strategy": strategy}
        count_row: dict[str, Any] = {"Strategy": strategy}
        for bucket in buckets:
            pnls = _pnls(
                [
                    t
                    for t in trades
                    if str(t.get("strategy") or "unknown") == strategy
                    and str(t.get(key) or "unknown") == bucket
                ]
            )
            count_row[bucket] = len(pnls)
            if not pnls:
                value_row[bucket] = None
            elif measure == "Total P&L":
                value_row[bucket] = round(sum(pnls), 2)
            elif measure == "Average trade":
                value_row[bucket] = round(sum(pnls) / len(pnls), 2)
            else:
                value_row[bucket] = round(len([p for p in pnls if p > 0]) / len(pnls), 4)
        values.append(value_row)
        counts.append(count_row)

    st.caption(measure)
    st.dataframe(pd.DataFrame(values).set_index("Strategy"), width="stretch")
    st.caption("Trades behind each cell")
    st.dataframe(pd.DataFrame(counts).set_index("Strategy"), width="stretch")

    caveat("An empty cell means the combination never occurred — not that it performed at zero.")
