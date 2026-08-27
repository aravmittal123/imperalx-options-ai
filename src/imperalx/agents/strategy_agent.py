"""Strategy Agent (spec §22).

Runs every enabled plugin, scores the candidates on one comparable scale, and
asks the selector for a decision — which may be ``NO_TRADE``.

The agent does not choose. :class:`~imperalx.scoring.ranking.StrategySelector`
chooses, from scored candidates, by documented rules. Keeping the choice out of
the agent is what makes it reproducible: the same candidates always produce the
same selection, whether they arrive through the graph or through the backtester.
"""

from __future__ import annotations

from typing import Any

from imperalx.agents.base import Agent
from imperalx.errors import StrategyError
from imperalx.options.chain import ChainAnalyzer
from imperalx.scoring.ranking import StrategySelector
from imperalx.scoring.scorer import StrategyScorer
from imperalx.strategies.base import StrategyContext
from imperalx.strategies.models import StrategyCandidate
from imperalx.strategies.registry import load_from_config


class StrategyAgent(Agent):
    name = "strategy"
    writes = ("candidates", "breakdowns", "selection")

    def __init__(self, config, feature_store=None, llm=None, audit=None) -> None:  # type: ignore[no-untyped-def]
        super().__init__(config, llm, audit)
        self.registry = load_from_config(config)
        self.analyzer = ChainAnalyzer(config)
        self.scorer = StrategyScorer(config, feature_store)
        self.selector = StrategySelector(config)

    def run(self, state: dict[str, Any]) -> dict[str, Any]:
        market_state = state.get("market_state")
        if market_state is None or market_state.chain is None:
            return {"stage": "strategy"}

        errors = list(state.get("errors", []))
        view = self.analyzer.build_view(market_state.chain, market_state.asof, market_state.event)

        candidates: list[StrategyCandidate] = []
        for strategy in self.registry:
            try:
                if not strategy.supports(market_state):
                    continue
                context = StrategyContext(
                    self.config, market_state, view, self.registry.spec(strategy.key)
                )
                candidates.extend(strategy.generate_candidates(context))
            except StrategyError as exc:
                errors.append(f"{strategy.key}: {exc}")
                self.log.error("strategy failed", strategy=strategy.key, error=str(exc))
            except Exception as exc:  # noqa: BLE001 - one plugin must not kill the run
                errors.append(f"{strategy.key}: unexpected {type(exc).__name__}: {exc}")
                self.log.exception("strategy raised unexpectedly", strategy=strategy.key)

        cap = self.config.strategies_runtime.max_total_candidates
        if len(candidates) > cap:
            candidates.sort(key=lambda c: -c.expected_edge)
            candidates = candidates[:cap]

        scored, breakdowns = self.scorer.score_all(candidates, market_state)
        selection = self.selector.select(scored, market_state, breakdowns)

        self.record(
            symbol=market_state.symbol,
            generated=len(scored),
            by_strategy={s: sum(1 for c in scored if c.strategy == s) for s in self.registry.keys},
            **selection.to_audit(),
        )

        return {
            "candidates": scored,
            "breakdowns": breakdowns,
            "selection": selection,
            "errors": errors,
            "stage": "strategy",
        }


__all__ = ["StrategyAgent"]
