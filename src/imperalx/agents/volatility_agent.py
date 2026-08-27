"""Volatility Agent (spec §13).

Wraps :class:`~imperalx.volatility.engine.VolatilityEngine`. Every reading —
realized volatility, implied volatility, expected move, term structure, skew —
is computed from bars and quotes. The agent's only addition is to record what
was and was not measurable, so a decision made on partial data is visible as
such in the audit log.
"""

from __future__ import annotations

from typing import Any

from imperalx.agents.base import Agent


class VolatilityAgent(Agent):
    name = "volatility"
    writes = ("volatility",)

    def run(self, state: dict[str, Any]) -> dict[str, Any]:
        market_state = state.get("market_state")
        if market_state is None:
            return {}
        vol = market_state.volatility
        self.record(
            symbol=vol.symbol,
            realized_volatility=vol.realized_volatility,
            implied_volatility=vol.implied_volatility,
            iv_rv_ratio=vol.iv_rv_ratio,
            expected_move_pct=vol.expected_move_pct,
            expected_move_method=vol.expected_move_method,
            term_structure=vol.term_structure_state,
            skew=vol.skew_state,
            unavailable=list(vol.notes),
        )
        return {"stage": "volatility"}


__all__ = ["VolatilityAgent"]
