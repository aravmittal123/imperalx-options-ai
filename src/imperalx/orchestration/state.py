"""The shared agent state (spec §23).

A ``TypedDict`` rather than a bag of loose values, so that a node writing a key
no other node expects is a type error rather than a runtime surprise.

Two properties are enforced by convention and by test:

* **Each key has exactly one writer.** ``Agent.writes`` declares which keys an
  agent may set, and a test asserts no two agents claim the same key. Shared
  mutable state with several writers is how an orchestration layer starts
  producing decisions nobody can trace.
* **Every decision lands in ``audit_log``.** Not a summary of a decision — the
  structured record the deterministic layer produced.
"""

from __future__ import annotations

from datetime import datetime
from typing import Any, TypedDict

from imperalx.data.schemas import MarketState
from imperalx.risk.veto import RiskDecision
from imperalx.scoring.ranking import SelectionResult
from imperalx.scoring.scorer import ScoreBreakdown
from imperalx.strategies.models import StrategyCandidate


class TradingState(TypedDict, total=False):
    """State passed between nodes of the agent graph."""

    # ---- inputs ----
    symbol: str
    asof: datetime
    equity: float

    # ---- produced by the agents, in order ----
    event_scan: dict[str, Any] | None
    market_state: MarketState | None
    candidates: list[StrategyCandidate]
    breakdowns: list[ScoreBreakdown]
    selection: SelectionResult | None
    risk_decision: RiskDecision | None
    approved: StrategyCandidate | None
    execution_result: dict[str, Any] | None
    performance: dict[str, Any] | None

    # ---- narration (never affects a decision) ----
    narration: dict[str, str]

    # ---- bookkeeping ----
    errors: list[str]
    audit_log: list[dict[str, Any]]
    stage: str


def initial_state(symbol: str, asof: datetime, equity: float = 100_000.0) -> TradingState:
    return TradingState(
        symbol=symbol.upper(),
        asof=asof,
        equity=equity,
        event_scan=None,
        market_state=None,
        candidates=[],
        breakdowns=[],
        selection=None,
        risk_decision=None,
        approved=None,
        execution_result=None,
        performance=None,
        narration={},
        errors=[],
        audit_log=[],
        stage="start",
    )


def outcome_of(state: TradingState) -> str:
    """One word describing where the run ended."""
    if state.get("market_state") is None:
        return "error" if state.get("errors") else "incomplete"
    selection = state.get("selection")
    if selection is None:
        return "incomplete"
    if not selection.is_trade:
        return "no_trade"
    decision = state.get("risk_decision")
    if decision is None:
        return "incomplete"
    if not decision.approved:
        return "vetoed"
    # A dry run builds the order and stops. Reporting that as "executed" would
    # make a demo look like a live session, which is exactly the confusion this
    # project cannot afford.
    execution = state.get("execution_result") or {}
    return "executed" if execution.get("submitted") else "approved"


def summarize(state: TradingState) -> dict[str, Any]:
    """Compact, JSON-safe view for the CLI, the dashboard and the audit log."""
    market_state = state.get("market_state")
    selection = state.get("selection")
    decision = state.get("risk_decision")
    approved = state.get("approved")
    return {
        "symbol": state.get("symbol"),
        "asof": state["asof"].isoformat() if state.get("asof") else None,
        "outcome": outcome_of(state),
        "stage": state.get("stage"),
        "regime": market_state.regime.label if market_state else None,
        "candidates": len(state.get("candidates", [])),
        "selected": selection.selected.strategy if (selection and selection.selected) else None,
        "score": selection.selected.score if (selection and selection.selected) else None,
        "risk_approved": decision.approved if decision else None,
        "risk_reasons": list(decision.reasons) if decision else [],
        "contracts": approved.contracts if approved else 0,
        "execution": state.get("execution_result"),
        "narration": state.get("narration", {}),
        "errors": state.get("errors", []),
        "audit_entries": len(state.get("audit_log", [])),
    }


__all__ = ["TradingState", "initial_state", "outcome_of", "summarize"]
