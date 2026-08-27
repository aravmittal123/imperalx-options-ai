"""Rendering widgets shared across pages.

Pure presentation. Nothing here computes a number, and nothing here can submit
an order — the dashboard has no execution provider by construction.
"""

from __future__ import annotations

from typing import Any

import streamlit as st

from components.theme import money, num, outcome_badge, outcome_note, pct, regime_chips


def metric_row(items: list[tuple[str, str]], *, help_texts: dict[str, str] | None = None) -> None:
    columns = st.columns(len(items))
    for column, (label, value) in zip(columns, items, strict=True):
        column.metric(label, value, help=(help_texts or {}).get(label))


def outcome_header(outcome: str) -> None:
    st.subheader(outcome_badge(outcome))
    note = outcome_note(outcome)
    if note:
        st.caption(note)

    if outcome == "no_trade":
        st.info(
            "**NO_TRADE is a working outcome, not a failure.** The system found "
            "nothing that cleared its thresholds. A system that always finds "
            "something to trade is rationalising, not selecting."
        )
    elif outcome == "vetoed":
        st.warning(
            "**The risk engine refused a trade the selector chose.** That is the "
            "gate doing its job. No LLM, agent or dashboard control can override it."
        )


def regime_panel(regime: Any) -> None:
    st.markdown(f"#### {regime_chips(regime.label)}")
    st.caption(f"classifier confidence {regime.confidence:.2f}")
    for line in regime.rationale:
        st.markdown(f"- {line}")


def volatility_panel(vol: Any) -> None:
    metric_row(
        [
            ("Realized vol", pct(vol.realized_volatility)),
            ("Implied vol", pct(vol.implied_volatility)),
            ("IV / RV", num(vol.iv_rv_ratio)),
            ("Expected move", pct(vol.expected_move_pct)),
        ],
        help_texts={
            "IV / RV": "Above 1 means the market is charging more than the "
            "underlying has recently delivered.",
            "Expected move": f"Method: {vol.expected_move_method}",
        },
    )
    metric_row(
        [
            ("Term structure", vol.term_structure_state),
            ("Skew", vol.skew_state),
            ("IV rank", pct(vol.iv_rank) if vol.iv_rank is not None else "—"),
            ("Estimator", vol.realized_estimator),
        ]
    )
    if vol.notes:
        with st.expander(f"{len(vol.notes)} reading(s) unavailable"):
            for note in vol.notes:
                st.markdown(f"- {note}")


def candidates_table(candidates: list[Any], selected_id: str | None = None) -> None:
    import pandas as pd

    if not candidates:
        st.info("No strategy produced a candidate for this market state.")
        return

    rows = [
        {
            "Strategy": c.strategy,
            "Score": round(c.score, 4),
            "Confidence": round(c.confidence, 3),
            "Expected edge": f"{c.expected_edge:+.3%}",
            "Max loss": round(c.max_loss, 2),
            "Max profit": "∞" if c.max_profit == float("inf") else round(c.max_profit, 2),
            "R:R": "∞" if c.reward_to_risk == float("inf") else c.reward_to_risk,
            "Move needed": pct(c.required_move_pct),
            "Liquidity": c.liquidity_score,
            "Regime fit": c.regime_fit_score,
            "History (n)": c.historical_sample_size,
            "Legs": c.leg_count,
            "DTE": c.days_to_expiration,
            "": "◀ SELECTED" if selected_id and c.candidate_id == selected_id else "",
        }
        for c in candidates
    ]
    st.dataframe(pd.DataFrame(rows), width="stretch", hide_index=True)


def risk_panel(decision: Any) -> None:
    import pandas as pd

    verdict = "APPROVED" if decision.approved else "REJECTED"
    colour = "green" if decision.approved else "red"
    st.markdown(f"### :{colour}[RISK GATE: {verdict}]")

    passed = [c for c in decision.checks if c.passed]
    st.caption(
        f"{len(passed)} of {len(decision.checks)} checks passed  ·  "
        f"risk score {decision.risk_score:.2f}"
    )
    for reason in decision.reasons:
        st.markdown(f"- {reason}")

    failed = [c for c in decision.checks if not c.passed]
    if failed:
        st.markdown("**Failed checks**")
        st.dataframe(pd.DataFrame([c.to_dict() for c in failed]), width="stretch", hide_index=True)
    with st.expander(f"All {len(decision.checks)} checks"):
        st.dataframe(
            pd.DataFrame([c.to_dict() for c in decision.checks]),
            width="stretch",
            hide_index=True,
        )
    if decision.sizing_detail:
        with st.expander("Position sizing"):
            st.json(decision.sizing_detail)


def positions_table(positions: list[dict[str, Any]]) -> None:
    import pandas as pd

    if not positions:
        st.caption("No open positions.")
        return
    frame = pd.DataFrame(positions)
    columns = [
        c
        for c in (
            "symbol",
            "strategy",
            "contracts",
            "expiration",
            "entry_cost",
            "pnl",
            "return_on_risk",
            "holding_days",
            "max_loss",
            "regime_label",
        )
        if c in frame.columns
    ]
    st.dataframe(frame[columns], width="stretch", hide_index=True)


def equity_chart(curve: list[Any], initial_equity: float) -> None:
    """Equity over time. Falls back to a table if plotting is unavailable."""
    if not curve:
        st.caption("No equity history yet.")
        return
    import pandas as pd

    frame = pd.DataFrame(
        {
            "timestamp": [p.timestamp for p in curve],
            "equity": [p.equity for p in curve],
            "exposure": [p.gross_exposure for p in curve],
        }
    ).set_index("timestamp")
    st.line_chart(frame[["equity"]], height=260)
    st.caption(f"starting equity {money(initial_equity)}  ·  {len(curve)} observation(s)")


def caveat(text: str) -> None:
    st.caption(f":grey[{text}]")


def synthetic_banner(is_synthetic: bool) -> None:
    if not is_synthetic:
        return
    st.warning(
        "**Synthetic data.** The option prices behind everything on this page "
        "come from a simulator, not a market. This demonstrates that the system "
        "works end to end; it is not evidence about strategy performance. "
        "See `docs/backtesting.md`.",
        icon="⚠️",
    )
