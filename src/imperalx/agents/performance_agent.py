"""Performance Agent (spec §46).

Records what the system decided and, once outcomes exist, what actually
happened. Its value is in the *pairing*: a strategy that made money for a reason
other than its stated thesis is indistinguishable from one that worked, unless
something writes down the prediction alongside the result.

Reports and recommends. Changes nothing (spec §47).
"""

from __future__ import annotations

from typing import Any

from imperalx.agents.base import Agent
from imperalx.data.feature_store import FeatureStore


class PerformanceAgent(Agent):
    name = "performance"
    writes = ("performance",)

    def __init__(  # type: ignore[no-untyped-def]
        self, config, feature_store: FeatureStore | None = None, llm=None, audit=None
    ) -> None:
        super().__init__(config, llm, audit)
        self.store = feature_store

    def run(self, state: dict[str, Any]) -> dict[str, Any]:
        from imperalx.orchestration.state import outcome_of

        market_state = state.get("market_state")
        selection = state.get("selection")
        decision = state.get("risk_decision")
        approved = state.get("approved")

        record: dict[str, Any] = {
            "symbol": state.get("symbol"),
            "outcome": outcome_of(state),  # type: ignore[arg-type]
            "regime": market_state.regime.label if market_state else None,
            "candidates": len(state.get("candidates", [])),
            "selected": selection.selected.strategy if (selection and selection.selected) else None,
            "score": selection.selected.score if (selection and selection.selected) else None,
            "risk_approved": decision.approved if decision else None,
            "contracts": approved.contracts if approved else 0,
        }

        if self.store is not None and market_state is not None:
            self.store.record_decision(
                market_state.symbol,
                market_state.asof,
                record["outcome"],
                record["selected"],
                record["score"],
                list(decision.reasons)
                if decision
                else (list(selection.reasons) if selection else []),
            )
            record["strategy_history"] = {
                key: self.store.strategy_stats(key)
                for key in sorted({c.strategy for c in state.get("candidates", [])})
            }

        self.record(**record)
        return {"performance": record, "stage": "performance"}


__all__ = ["PerformanceAgent"]
