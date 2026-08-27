"""Strategy Candidates: every structure proposed, and why one of them won."""

from __future__ import annotations

import streamlit as st

from components.theme import money, num, pct, truncate
from components.widgets import candidates_table, caveat, synthetic_banner
from context import DashboardContext


def render(ctx: DashboardContext) -> None:
    st.header("Strategy Candidates")
    synthetic_banner(ctx.is_synthetic)

    if ctx.result is None:
        st.error(f"The pipeline could not run for {ctx.symbol}: {ctx.error}")
        return

    result = ctx.result
    selected = result.selection.selected if result.selection else None
    candidates_table(result.candidates, selected.candidate_id if selected else None)

    if not result.candidates:
        caveat(
            "Every strategy module declined to propose for this market state. "
            "That is a normal outcome — strategies are not obliged to have an "
            "opinion about every day."
        )
        return

    st.divider()
    _breakdown(ctx)

    st.divider()
    _structure(ctx)


def _breakdown(ctx: DashboardContext) -> None:
    result = ctx.result
    assert result is not None
    if not result.breakdowns:
        return

    st.subheader("Score breakdown")
    st.caption(
        "Each dimension is normalised against an **absolute** scale, not against "
        "the other candidates. A weak field does not promote a weak candidate."
    )

    labels = [f"{b.strategy} — {b.score:.3f}" for b in result.breakdowns]
    chosen = st.selectbox("Candidate", labels, key="score_breakdown")
    breakdown = result.breakdowns[labels.index(chosen)]
    detail = breakdown.to_dict()

    components = detail.get("components") or {}
    weights = detail.get("weights") or {}
    if components and weights:
        import pandas as pd

        rows = [
            {
                "Dimension": name.replace("_", " "),
                "Raw": round(float(value), 4),
                "Weight": round(float(weights.get(name, 0.0)), 4),
                "Contribution": round(float(value) * float(weights.get(name, 0.0)), 4),
            }
            for name, value in components.items()
        ]
        rows.sort(key=lambda r: r["Contribution"], reverse=True)
        st.dataframe(pd.DataFrame(rows), width="stretch", hide_index=True)

    with st.expander("Raw breakdown"):
        st.json(detail)


def _structure(ctx: DashboardContext) -> None:
    result = ctx.result
    assert result is not None

    names = [f"{c.strategy} ({c.candidate_id[:8]})" for c in result.candidates]
    chosen = st.selectbox("Structure", names, key="structure_pick")
    candidate = result.candidates[names.index(chosen)]

    st.subheader(f"{candidate.strategy}")
    st.code(candidate.describe(), language=None)

    cols = st.columns(4)
    cols[0].metric("Max loss", money(candidate.max_loss))
    cols[1].metric(
        "Max profit",
        "unbounded" if candidate.max_profit == float("inf") else money(candidate.max_profit),
    )
    cols[2].metric("Move needed", pct(candidate.required_move_pct))
    cols[3].metric("Expected edge", f"{candidate.expected_edge:+.3%}")

    st.caption(
        f"defined risk: {'yes' if candidate.is_defined_risk else 'no'}  ·  "
        f"{candidate.leg_count} legs  ·  {candidate.days_to_expiration} DTE  ·  "
        f"confidence {num(candidate.confidence, 3)}  ·  "
        f"break-evens {', '.join(money(b) for b in candidate.break_evens) or '—'}"
    )

    for line in candidate.rationale:
        st.markdown(f"- {line}")
    for warning in candidate.warnings:
        st.warning(truncate(warning, 400))

    caveat(
        "Max loss and the payoff shape are derived from the legs by the payoff "
        "analyser — never supplied by a strategy module or a language model."
    )
