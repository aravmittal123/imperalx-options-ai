"""Risk Agent (spec §20, §21) — the node with veto authority.

The thinnest agent in the system, on purpose. It calls
:class:`~imperalx.risk.engine.RiskEngine` and records the verdict. It adds no
judgement, consults no model, and has no path by which a rejection can be
softened, retried or overridden.

That is the point. Every other agent in the graph can be replaced, reordered or
deleted. This one is the gate, and its behaviour must be identical whether it is
reached through the graph, the backtester, or a direct call in a test.
"""

from __future__ import annotations

from typing import Any

from imperalx.agents.base import Agent
from imperalx.risk.engine import RiskEngine


class RiskAgent(Agent):
    name = "risk"
    writes = ("risk_decision", "approved")

    def __init__(self, config, llm=None, audit=None) -> None:  # type: ignore[no-untyped-def]
        # The LLM is accepted for interface symmetry and never used: no model
        # participates in a risk decision.
        super().__init__(config, llm=None, audit=audit)
        self.engine = RiskEngine(config)

    def run(self, state: dict[str, Any]) -> dict[str, Any]:
        selection = state.get("selection")
        market_state = state.get("market_state")
        if selection is None or not selection.is_trade or market_state is None:
            return {"stage": "risk"}

        candidate = selection.selected
        assert candidate is not None
        decision = self.engine.evaluate(candidate, market_state)
        self.record(**decision.to_audit())

        approved = candidate.with_size(decision.max_position_size) if decision.approved else None
        if approved is None:
            self.log.info("trade vetoed", symbol=candidate.symbol, reasons=list(decision.reasons))
        else:
            self.log.info(
                "trade approved",
                symbol=candidate.symbol,
                strategy=approved.strategy,
                contracts=approved.contracts,
            )
        return {"risk_decision": decision, "approved": approved, "stage": "risk"}


__all__ = ["RiskAgent"]
