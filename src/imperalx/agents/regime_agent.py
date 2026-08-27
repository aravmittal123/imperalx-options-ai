"""Regime Agent (spec §12).

Wraps the deterministic classifier. Adds no judgement of its own: the regime
label is produced by explicit, reproducible rules, because every
regime-conditional performance statistic in the research layer depends on the
same day being labelled the same way on every run.
"""

from __future__ import annotations

from typing import Any

from imperalx.agents.base import Agent
from imperalx.regime.classifier import build_classifier


class RegimeAgent(Agent):
    name = "regime"
    writes = ("regime",)

    def __init__(self, config, llm=None, audit=None) -> None:  # type: ignore[no-untyped-def]
        super().__init__(config, llm, audit)
        self.classifier = build_classifier(config)

    def run(self, state: dict[str, Any]) -> dict[str, Any]:
        market_state = state.get("market_state")
        if market_state is None:
            return {}
        regime = market_state.regime
        self.record(
            symbol=regime.symbol,
            label=regime.label,
            confidence=regime.confidence,
            features=regime.features,
            rationale=list(regime.rationale),
        )
        return {"stage": "regime"}


__all__ = ["RegimeAgent"]
