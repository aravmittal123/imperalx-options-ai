"""Conditional routing between graph nodes.

The graph is not a straight line, and the branches are where the design shows.
Three of them short-circuit the run, and all three are *successful* outcomes,
not error paths:

* no market state could be built (data genuinely unavailable) -> stop;
* the selector returned ``NO_TRADE`` -> skip risk and execution, go to reporting;
* the risk engine vetoed -> skip execution, go to reporting.

Routing decisions are pure functions of the state, so the graph's control flow
is as reproducible as the arithmetic inside it.
"""

from __future__ import annotations

from imperalx.orchestration.state import TradingState

CONTINUE = "continue"
STOP = "stop"
SKIP_TO_REPORT = "report"


def after_market_state(state: TradingState) -> str:
    """Stop when there is no usable market state — never trade blind."""
    return CONTINUE if state.get("market_state") is not None else STOP


def after_strategy(state: TradingState) -> str:
    """``NO_TRADE`` is a complete answer; it goes straight to reporting."""
    selection = state.get("selection")
    if selection is None or not selection.is_trade:
        return SKIP_TO_REPORT
    return CONTINUE


def after_risk(state: TradingState) -> str:
    """A veto ends the run before execution. There is no retry branch."""
    decision = state.get("risk_decision")
    if decision is None or not decision.approved or state.get("approved") is None:
        return SKIP_TO_REPORT
    return CONTINUE


def describe_routes() -> dict[str, dict[str, str]]:
    """The routing table, for documentation and for the dashboard."""
    return {
        "market_state": {
            CONTINUE: "regime",
            STOP: "END — no usable market data",
        },
        "strategy": {
            CONTINUE: "risk",
            SKIP_TO_REPORT: "performance — NO_TRADE",
        },
        "risk": {
            CONTINUE: "execution",
            SKIP_TO_REPORT: "performance — vetoed",
        },
    }


__all__ = [
    "CONTINUE",
    "SKIP_TO_REPORT",
    "STOP",
    "after_market_state",
    "after_risk",
    "after_strategy",
    "describe_routes",
]
