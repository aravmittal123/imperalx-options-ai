"""AI Decision: the narrative layer, with its boundary stated plainly.

The point of this page is not to show that a language model was involved. It is
to show *where* it was involved and where it was not — because the honest answer
to "did the AI pick this trade?" is no, and that is easier to demonstrate than
to assert.
"""

from __future__ import annotations

import streamlit as st

from components.theme import num
from components.widgets import caveat, outcome_header, synthetic_banner
from context import DashboardContext

BOUNDARY = """
| Stage | Decided by | Could an LLM change it? |
|---|---|---|
| Regime classification | deterministic rule set over measured features | no |
| Volatility measurement | estimators over price history and quotes | no |
| Candidate construction | strategy modules, from the live chain | no |
| Payoff, max loss, defined risk | payoff analyser, derived from the legs | no |
| Scoring and ranking | weighted absolute scoring from `configs/` | no |
| Risk approval and sizing | deterministic risk engine | **no — it holds the veto** |
| Explanation and summary | language model, when configured | yes, this only |
"""


def render(ctx: DashboardContext) -> None:
    st.header("AI Decision")
    synthetic_banner(ctx.is_synthetic)

    st.caption(
        "Every number on this page was computed deterministically. The language "
        "model explains decisions; it never makes them."
    )

    if ctx.result is None:
        st.error(f"The pipeline could not run for {ctx.symbol}: {ctx.error}")
        return

    result = ctx.result
    outcome_header(ctx.outcome)

    st.divider()
    st.subheader("Where the model is allowed to act")
    st.markdown(BOUNDARY)
    caveat(
        "This table is the architecture, not a policy note: the risk engine "
        "returns a frozen decision and the execution path refuses to submit "
        "without one. There is no code path that lets a model overrule it."
    )

    if result.market_state is not None:
        st.divider()
        st.subheader("Market reasoning")
        st.caption("Produced by the classifier — these are its rule firings, verbatim.")
        for line in result.market_state.regime.rationale:
            st.markdown(f"- {line}")

    if result.selection is not None:
        st.divider()
        st.subheader("Selection")
        decision = result.selection.decision
        st.markdown(f"**{str(decision.value).upper()}**")
        if result.selection.selected is not None:
            st.caption(
                f"{result.selection.selected.strategy}  ·  "
                f"score {num(result.selection.selected.score, 3)}"
            )
        for reason in result.selection.reasons:
            st.markdown(f"- {reason}")
        if not result.selection.selected:
            st.info(
                "The selector declined. NO_TRADE is one of its allowed answers, "
                "and it is the answer whenever nothing clears the absolute bar."
            )

    st.divider()
    st.subheader("Narrative")
    _narrative(ctx)


def _narrative(ctx: DashboardContext) -> None:
    from imperalx.config import get_secrets
    from imperalx.llm.base import build_llm

    provider = build_llm(ctx.config, get_secrets())
    if not provider.available:
        st.info(
            "**No language model is configured for this run.** Everything above "
            "was produced without one — which is the point rather than a "
            "limitation: the system reaches the same decision, with the same "
            "explanations, with narration switched off."
        )
        caveat(
            f"configured provider `{ctx.config.llm.provider}`, model "
            f"`{ctx.config.llm.model}` — set an API key in `.env` to enable narration"
        )
        return

    st.caption(
        f"provider `{provider.name}`  ·  model `{ctx.config.llm.model}`  ·  "
        "explanation only — these fields are refused in model output: "
        + ", ".join(f"`{f}`" for f in ctx.config.llm.forbidden_output_fields)
    )
    st.caption(
        "Narration runs in the agent graph (`imperalx analyze --explain`), not "
        "in the dashboard: a page that calls a model on every re-render would "
        "bill you for scrolling."
    )
