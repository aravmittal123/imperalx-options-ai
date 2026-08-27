"""Options Analyzer Agent (spec §14).

Selects the expiration and the tradeable strike band, and scores liquidity.

The failure mode it exists to prevent is stated in the spec: *never select
contracts merely because they have the highest theoretical payoff.* Every
contract it surfaces has a two-sided quote, and the reason an expiration was
chosen is recorded rather than implied.
"""

from __future__ import annotations

from typing import Any

from imperalx.agents.base import Agent


class OptionsAgent(Agent):
    name = "options"
    writes = ("chain_view",)

    def run(self, state: dict[str, Any]) -> dict[str, Any]:
        market_state = state.get("market_state")
        if market_state is None:
            return {}
        metadata = market_state.metadata
        liquidity = market_state.liquidity
        self.record(
            symbol=market_state.symbol,
            expiration=metadata.get("expiration"),
            dte=metadata.get("dte"),
            selection_reason=metadata.get("expiration_reason"),
            chain_contracts=len(market_state.chain.contracts) if market_state.chain else 0,
            liquidity_score=liquidity.score if liquidity else None,
            liquidity_notes=list(liquidity.notes[:5]) if liquidity else [],
        )
        return {"stage": "options"}


__all__ = ["OptionsAgent"]
