"""Risk Gate: this run's verdict, and every limit currently in force."""

from __future__ import annotations

import streamlit as st

from components.widgets import caveat, risk_panel
from context import DashboardContext
from imperalx.risk.engine import RiskEngine

VETO_NOTE = """
The risk engine holds veto authority, and the shape of the code is what enforces
it rather than a convention anyone has to remember:

* `RiskDecision` is frozen, and a rejected decision has its size forced to zero
  on construction — a rejection cannot be edited into an approval.
* `ExecutionProvider.submit_order` asserts approval before dispatching, and
  adapters implement `_submit`; none of them can reach the broker directly.
* A missing decision is treated as a rejection, so forgetting to pass one fails
  closed.

Nothing on this dashboard, in the agent graph, or in any model response can
override a rejection.
"""


def render(ctx: DashboardContext) -> None:
    st.header("Risk Gate")

    if ctx.result is not None and ctx.result.risk_decision is not None:
        risk_panel(ctx.result.risk_decision)
        st.divider()
    elif ctx.result is not None and ctx.outcome == "no_trade":
        st.info(
            "The risk engine was not consulted: the selector produced NO_TRADE, "
            "so there was nothing to approve. The limits below still stand."
        )
        st.divider()

    st.subheader("Veto authority")
    st.markdown(VETO_NOTE)

    st.divider()
    st.subheader("Limits in force")
    st.json(RiskEngine(ctx.config).describe_limits())
    caveat(f"loaded from `configs/risk.yaml` for environment `{ctx.env}`")

    st.divider()
    st.subheader("Scoring weights")
    st.json(ctx.config.scoring.weights.as_dict())
    caveat(
        "Weights, thresholds and limits live in `configs/`. Changing behaviour "
        "requires no code edit — and changing a limit is a reviewed change to a "
        "tracked file, not a control on this page."
    )

    st.divider()
    st.subheader("Execution mode")
    st.json(
        {
            "mode": ctx.config.execution.mode,
            "provider": ctx.config.execution.provider,
            "dry_run": ctx.config.execution.dry_run,
            "dashboard_can_trade": False,
        }
    )
    caveat(
        "The dashboard holds no execution provider. There is no control here "
        "that switches the system to live trading, because there is nothing for "
        "such a control to talk to."
    )
