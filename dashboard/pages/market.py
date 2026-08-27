"""Current Market: regime, volatility and the option chain the decision saw."""

from __future__ import annotations

import streamlit as st

from components.theme import money, num, pct
from components.widgets import caveat, metric_row, regime_panel, synthetic_banner, volatility_panel
from context import DashboardContext


def render(ctx: DashboardContext) -> None:
    st.header("Current Market")
    synthetic_banner(ctx.is_synthetic)

    if ctx.result is None or ctx.result.market_state is None:
        st.warning(
            f"No market state could be built for {ctx.symbol} at {ctx.asof:%Y-%m-%d}. "
            + (ctx.error or "The provider returned insufficient history.")
        )
        return

    state = ctx.result.market_state

    metric_row(
        [
            ("Underlying", money(state.underlying_price)),
            ("As of", f"{state.asof:%Y-%m-%d}"),
            ("Liquidity", num(state.liquidity.score) if state.liquidity else "—"),
            ("Contracts in chain", str(len(state.chain.contracts)) if state.chain else "—"),
        ]
    )

    st.divider()
    st.subheader("Regime")
    regime_panel(state.regime)

    st.divider()
    st.subheader("Volatility")
    volatility_panel(state.volatility)
    caveat(
        "Realized volatility is measured from history; implied volatility is "
        "inverted from mid quotes. Where the inversion is not identifiable — a "
        "deep in-the-money option with no time value — no number is produced."
    )

    if ctx.result.event_scan is not None and ctx.result.event_scan.events:
        st.divider()
        st.subheader("Events")
        for event in ctx.result.event_scan.events:
            st.markdown(
                f"- **{event.event_type}** on {event.event_timestamp:%Y-%m-%d} — "
                f"importance {event.importance:.2f} (`{event.source}`)"
            )

    st.divider()
    with st.expander("Regime features (the inputs to the classifier)"):
        st.json(state.regime.features)
        caveat(
            "The classifier is a deterministic rule set over these features. "
            "No model is fitted at decision time and no LLM is consulted."
        )

    if state.liquidity is not None:
        with st.expander("Liquidity detail"):
            liquidity = state.liquidity
            st.json(liquidity.model_dump(mode="json"))
            st.caption(
                f"worst spread {pct(liquidity.worst_spread_pct)}  ·  "
                f"min open interest {liquidity.min_open_interest:,}  ·  "
                f"min volume {liquidity.min_volume:,}"
            )
            st.caption(
                "This score is a pre-filter. The authoritative liquidity gate is "
                "in the risk engine, not here."
            )
