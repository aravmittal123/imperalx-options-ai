"""The strategy scoring engine (spec §17).

Takes candidates from any number of strategy plugins and puts them on one
comparable scale, using configurable weights over six dimensions:

===========================  ====================================================
``expected_edge``            Model expected P&L under our forecast distribution
``regime_fit``               Does this structure suit the classified regime
``historical_performance``   How has this strategy done in this regime before
``liquidity``                Can we actually get in and out
``transaction_cost``         What fraction of the premium friction eats
``risk_efficiency``          Is the risk taken proportionate to the edge
===========================  ====================================================

Three design decisions worth stating explicitly:

**The scorer is separate from the strategies.**  A plugin estimates its own
edge and nothing else.  If plugins scored themselves, the scores would not be
comparable, and a plugin author could — accidentally or otherwise — inflate
their strategy's standing.

**Historical performance is shrunk toward a prior.**  A strategy with three
wins does not get a 1.0.  ``(n*win_rate + w*prior) / (n + w)`` with
``w = scoring.historical_prior_weight`` means it takes real sample size to move
away from the prior.  This is the main defence against the research layer
overfitting to a handful of lucky trades.

**Score and confidence are separate numbers.**  See
:func:`~imperalx.scoring.metrics.confidence_from`.
"""

from __future__ import annotations

from dataclasses import dataclass

from imperalx.config import AppConfig
from imperalx.data.feature_store import FeatureStore
from imperalx.data.schemas import MarketState
from imperalx.logging import get_logger
from imperalx.scoring import metrics
from imperalx.strategies.models import StrategyCandidate

log = get_logger("scoring.scorer")


@dataclass(frozen=True, slots=True)
class ScoreBreakdown:
    """Per-dimension detail behind one candidate's score. Audited, not discarded."""

    candidate_id: str
    strategy: str
    components: dict[str, float]
    weights: dict[str, float]
    score: float
    confidence: float
    notes: tuple[str, ...] = ()

    def to_dict(self) -> dict[str, object]:
        return {
            "candidate_id": self.candidate_id,
            "strategy": self.strategy,
            "components": {k: round(v, 4) for k, v in self.components.items()},
            "weights": self.weights,
            "contributions": {
                k: round(v * self.weights.get(k, 0.0), 4) for k, v in self.components.items()
            },
            "score": self.score,
            "confidence": self.confidence,
            "notes": list(self.notes),
        }


class StrategyScorer:
    """Scores candidates on a common, absolute scale."""

    def __init__(self, config: AppConfig, feature_store: FeatureStore | None = None) -> None:
        self.config = config
        self.cfg = config.scoring
        self.store = feature_store

    # ---- public API -----------------------------------------------------

    def score(
        self, candidate: StrategyCandidate, market_state: MarketState
    ) -> tuple[StrategyCandidate, ScoreBreakdown]:
        """Return the candidate with ``score``/``confidence`` set, plus the breakdown."""
        notes: list[str] = []
        weights = self.cfg.weights.as_dict()

        edge_component = metrics.edge_score(candidate.expected_edge)
        regime_component = metrics.clamp(candidate.regime_fit_score)
        historical_component, sample = self._historical(candidate, market_state, notes)
        liquidity_component = metrics.clamp(candidate.liquidity_score)
        cost_component = metrics.clamp(candidate.transaction_cost_score)
        risk_component = self._risk_efficiency(candidate)

        components = {
            "expected_edge": edge_component,
            "regime_fit": regime_component,
            "historical_performance": historical_component,
            "liquidity": liquidity_component,
            "transaction_cost": cost_component,
            "risk_efficiency": risk_component,
        }

        raw_score = metrics.blend(components, weights)

        # A negative expected edge caps the total score at the neutral midpoint.
        # Without this, strong liquidity and a good regime fit could carry a
        # structure the model expects to lose money on into the top of the ranking.
        if candidate.expected_edge < 0:
            capped = min(raw_score, 0.50)
            if capped < raw_score:
                notes.append("score capped at 0.50: model expected edge is negative")
            raw_score = capped

        # Undefined risk cannot be scored into acceptability. The risk engine
        # will veto it regardless; capping here keeps it out of the ranking too.
        if not candidate.is_defined_risk:
            raw_score = min(raw_score, 0.30)
            notes.append("score capped at 0.30: structure is not defined-risk")

        completeness = self._data_completeness(candidate, market_state, notes)
        confidence = metrics.confidence_from(
            regime_confidence=market_state.regime.confidence,
            liquidity_score=liquidity_component,
            historical_sample=sample,
            data_completeness=completeness,
            warnings=len(candidate.warnings),
        )

        scored = candidate.with_scores(
            score=raw_score,
            confidence=confidence,
            historical_score=historical_component,
            historical_sample_size=sample,
            risk_efficiency_score=risk_component,
        )
        breakdown = ScoreBreakdown(
            candidate_id=candidate.candidate_id,
            strategy=candidate.strategy,
            components=components,
            weights=weights,
            score=raw_score,
            confidence=confidence,
            notes=tuple(notes),
        )
        return scored, breakdown

    def score_all(
        self, candidates: list[StrategyCandidate], market_state: MarketState
    ) -> tuple[list[StrategyCandidate], list[ScoreBreakdown]]:
        scored: list[StrategyCandidate] = []
        breakdowns: list[ScoreBreakdown] = []
        for candidate in candidates:
            s, b = self.score(candidate, market_state)
            scored.append(s)
            breakdowns.append(b)
        scored.sort(key=lambda c: (-c.score, -c.confidence))
        log.debug(
            "scored candidates",
            count=len(scored),
            best=round(scored[0].score, 4) if scored else None,
        )
        return scored, breakdowns

    # ---- components ------------------------------------------------------

    def _historical(
        self, candidate: StrategyCandidate, market_state: MarketState, notes: list[str]
    ) -> tuple[float, int]:
        """Shrunk historical win rate for this strategy in this regime."""
        if self.store is None:
            notes.append("no feature store: historical component is the prior")
            return self.cfg.historical_prior_mean, 0

        score, sample = self.store.historical_score(
            candidate.strategy,
            market_state.regime.label,
            self.cfg.historical_prior_weight,
            self.cfg.historical_prior_mean,
        )
        if sample == 0:
            notes.append("no trade history for this strategy: historical component is the prior")
        elif sample < 10:
            notes.append(f"thin trade history ({sample} trades): heavily shrunk toward the prior")
        return score, sample

    def _risk_efficiency(self, candidate: StrategyCandidate) -> float:
        notional = candidate.underlying_price * self.config.strategies_runtime.contract_multiplier
        return metrics.risk_efficiency(
            max_loss=candidate.max_loss,
            notional=notional,
            reward_to_risk=candidate.reward_to_risk,
        )

    def _data_completeness(
        self, candidate: StrategyCandidate, market_state: MarketState, notes: list[str]
    ) -> float:
        """Fraction of the inputs a full analysis would have had.

        Feeds confidence, never the score: missing data should make us less sure,
        not make a candidate look worse than one measured on complete data.
        """
        checks = {
            "implied_volatility": candidate.implied_volatility is not None,
            "realized_volatility": candidate.realized_volatility is not None,
            "expected_move": candidate.expected_move_pct is not None,
            "term_structure": market_state.volatility.term_structure_state != "unknown",
            "skew": market_state.volatility.skew_state != "unknown",
            "greeks": all(leg.delta is not None for leg in candidate.legs),
        }
        missing = [k for k, ok in checks.items() if not ok]
        if missing:
            notes.append(f"missing inputs: {', '.join(missing)}")
        return (len(checks) - len(missing)) / len(checks)


__all__ = ["ScoreBreakdown", "StrategyScorer"]
