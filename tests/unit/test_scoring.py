"""Scoring and selection tests — including the ``NO_TRADE`` outcome.

Principle 4 says ``NO_TRADE`` is a valid outcome. These tests treat it as a
first-class behaviour to verify rather than an error path, and check each of the
documented reasons the selector can decline.
"""

from __future__ import annotations

import pytest

from imperalx.config import load_config
from imperalx.scoring import metrics
from imperalx.scoring.ranking import Decision, StrategySelector
from imperalx.scoring.scorer import StrategyScorer


class TestNormalisation:
    def test_zero_edge_maps_to_the_midpoint(self) -> None:
        assert metrics.edge_score(0.0) == pytest.approx(0.5)

    def test_negative_edge_never_exceeds_the_midpoint(self) -> None:
        """The most important property: losing trades cannot score well on edge."""
        for edge in (-0.0001, -0.001, -0.05, -1.0):
            assert metrics.edge_score(edge) < 0.5

    def test_edge_score_is_monotone(self) -> None:
        scores = [metrics.edge_score(e) for e in (-0.01, -0.001, 0.0, 0.001, 0.01)]
        assert scores == sorted(scores)

    def test_reference_edge_maps_near_the_target(self) -> None:
        assert metrics.edge_score(metrics.EDGE_REFERENCE) == pytest.approx(0.875, abs=0.01)

    def test_saturating_never_reaches_one(self) -> None:
        """No single dimension may contribute a perfect score, even for an
        absurd input — the ceiling is enforced, not left to float arithmetic."""
        assert metrics.saturating(1e9, 2.5) == metrics.SINGLE_DIMENSION_CEILING
        assert metrics.saturating(1e9, 2.5) < 1.0
        assert metrics.saturating(1e300, 0.001) < 1.0

    def test_uncapped_reward_scores_high_but_not_maximal(self) -> None:
        """Uncapped upside is real but not free — it must not auto-win."""
        assert metrics.reward_score(float("inf")) == 0.90
        assert metrics.reward_score(float("inf")) < 1.0

    def test_cost_score_falls_as_friction_rises(self) -> None:
        scores = [metrics.cost_score(c) for c in (0.0, 0.05, 0.15, 0.40)]
        assert scores == sorted(scores, reverse=True)
        assert scores[0] == pytest.approx(1.0)

    def test_blend_renormalises_over_present_components(self) -> None:
        """A missing component must not be treated as a zero."""
        weights = {"a": 0.5, "b": 0.3, "c": 0.2}
        full = metrics.blend({"a": 1.0, "b": 1.0, "c": 1.0}, weights)
        partial = metrics.blend({"a": 1.0, "b": 1.0}, weights)
        assert full == pytest.approx(1.0)
        assert partial == pytest.approx(1.0), "missing 'c' must not drag the score down"

    def test_confidence_rises_with_sample_size(self) -> None:
        thin = metrics.confidence_from(0.8, 0.8, historical_sample=0)
        thick = metrics.confidence_from(0.8, 0.8, historical_sample=200)
        assert thick > thin

    def test_confidence_falls_with_warnings(self) -> None:
        clean = metrics.confidence_from(0.8, 0.8, 50, warnings=0)
        noisy = metrics.confidence_from(0.8, 0.8, 50, warnings=4)
        assert noisy < clean


class TestScorer:
    def test_scores_are_bounded(self, config, vertical_candidate, market_state) -> None:
        scored, breakdown = StrategyScorer(config).score(vertical_candidate, market_state)
        assert 0.0 <= scored.score <= 1.0
        assert 0.0 <= scored.confidence <= 1.0
        assert breakdown.components

    def test_negative_edge_caps_the_score(self, config, vertical_candidate, market_state) -> None:
        """No amount of liquidity or regime fit rescues a negative expected edge."""
        losing = vertical_candidate.with_scores(
            expected_edge=-0.01,
            liquidity_score=1.0,
            regime_fit_score=1.0,
            transaction_cost_score=1.0,
        )
        scored, breakdown = StrategyScorer(config).score(losing, market_state)
        assert scored.score <= 0.50
        assert any("negative" in note for note in breakdown.notes)

    def test_undefined_risk_is_capped_hard(self, config, naked_candidate, market_state) -> None:
        scored, breakdown = StrategyScorer(config).score(naked_candidate, market_state)
        assert scored.score <= 0.30
        assert any("defined-risk" in note for note in breakdown.notes)

    def test_historical_component_is_the_prior_without_history(
        self, config, vertical_candidate, market_state, store
    ) -> None:
        scored, _ = StrategyScorer(config, store).score(vertical_candidate, market_state)
        assert scored.historical_score == pytest.approx(config.scoring.historical_prior_mean)
        assert scored.historical_sample_size == 0

    def test_history_is_shrunk_toward_the_prior(
        self, config, vertical_candidate, market_state, store
    ) -> None:
        """Three wins must not produce a 1.0 historical score."""
        for i in range(3):
            store.record_trade(
                {
                    "trade_id": f"t{i}",
                    "symbol": "TEST",
                    "strategy": "bull_call_spread",
                    "regime_label": market_state.regime.label,
                    "entry_time": market_state.asof,
                    "contracts": 1,
                    "entry_cost": 100.0,
                    "pnl": 50.0,
                }
            )
        scored, _ = StrategyScorer(config, store).score(vertical_candidate, market_state)
        assert scored.historical_sample_size == 3
        assert scored.historical_score < 0.65, "a 3-trade sample should stay near the prior"

    def test_a_large_sample_moves_the_score(
        self, config, vertical_candidate, market_state, store
    ) -> None:
        for i in range(200):
            store.record_trade(
                {
                    "trade_id": f"t{i}",
                    "symbol": "TEST",
                    "strategy": "bull_call_spread",
                    "regime_label": market_state.regime.label,
                    "entry_time": market_state.asof,
                    "contracts": 1,
                    "entry_cost": 100.0,
                    "pnl": 50.0 if i % 4 else -30.0,
                }
            )
        scored, _ = StrategyScorer(config, store).score(vertical_candidate, market_state)
        assert scored.historical_sample_size == 200
        assert scored.historical_score > 0.65

    def test_breakdown_contributions_sum_to_the_score(
        self, config, vertical_candidate, market_state
    ) -> None:
        _, breakdown = StrategyScorer(config).score(vertical_candidate, market_state)
        total = sum(breakdown.to_dict()["contributions"].values())
        assert total == pytest.approx(breakdown.score, abs=0.001)

    def test_scoring_is_deterministic(self, config, vertical_candidate, market_state) -> None:
        scorer = StrategyScorer(config)
        first, _ = scorer.score(vertical_candidate, market_state)
        second, _ = scorer.score(vertical_candidate, market_state)
        assert first.score == second.score and first.confidence == second.confidence

    def test_weights_are_configurable(self, vertical_candidate, market_state) -> None:
        """Principle 5: change the weights, change the score — no code edit."""
        edge_heavy = load_config(
            "backtest",
            overrides={
                "scoring": {
                    "weights": {
                        "expected_edge": 1.0,
                        "regime_fit": 0.0,
                        "historical_performance": 0.0,
                        "liquidity": 0.0,
                        "transaction_cost": 0.0,
                        "risk_efficiency": 0.0,
                    }
                }
            },
        )
        scored, _ = StrategyScorer(edge_heavy).score(vertical_candidate, market_state)
        assert scored.score == pytest.approx(
            metrics.edge_score(vertical_candidate.expected_edge), abs=0.001
        )


class TestSelectorNoTrade:
    """Every documented reason the selector declines to trade (Principle 4)."""

    def test_no_candidates_means_no_trade(self, config, market_state) -> None:
        result = StrategySelector(config).select([], market_state)
        assert result.decision is Decision.NO_TRADE
        assert not result.is_trade
        assert "no strategy produced a candidate" in result.reasons[0]

    def test_low_score_means_no_trade(self, config, vertical_candidate, market_state) -> None:
        weak = vertical_candidate.with_scores(score=0.40, confidence=0.90, expected_edge=0.01)
        result = StrategySelector(config).select([weak], market_state)
        assert result.decision is Decision.NO_TRADE
        assert any("below the minimum" in r for r in result.reasons)

    def test_low_confidence_means_no_trade(self, config, vertical_candidate, market_state) -> None:
        unsure = vertical_candidate.with_scores(score=0.90, confidence=0.10, expected_edge=0.01)
        result = StrategySelector(config).select([unsure], market_state)
        assert result.decision is Decision.NO_TRADE
        assert any("confidence" in r for r in result.reasons)

    def test_non_positive_edge_means_no_trade(
        self, config, vertical_candidate, market_state
    ) -> None:
        flat = vertical_candidate.with_scores(score=0.95, confidence=0.95, expected_edge=0.0)
        result = StrategySelector(config).select([flat], market_state)
        assert result.decision is Decision.NO_TRADE
        assert any("expected edge" in r for r in result.reasons)

    def test_undefined_risk_means_no_trade(self, config, naked_candidate, market_state) -> None:
        perfect = naked_candidate.with_scores(score=0.99, confidence=0.99, expected_edge=0.05)
        result = StrategySelector(config).select([perfect], market_state)
        assert result.decision is Decision.NO_TRADE
        assert any("defined-risk" in r for r in result.reasons)

    def test_ambiguity_near_the_threshold_means_no_trade(
        self, config, vertical_candidate, straddle_candidate, market_state
    ) -> None:
        """Two indistinguishable candidates, neither comfortably clear: wait."""
        a = vertical_candidate.with_scores(score=0.660, confidence=0.90, expected_edge=0.005)
        b = straddle_candidate.with_scores(score=0.655, confidence=0.90, expected_edge=0.005)
        result = StrategySelector(config).select([a, b], market_state)
        assert result.decision is Decision.NO_TRADE
        assert any("indistinguishable" in r for r in result.reasons)

    def test_ambiguity_well_above_the_threshold_still_trades(
        self, config, vertical_candidate, straddle_candidate, market_state
    ) -> None:
        a = vertical_candidate.with_scores(score=0.880, confidence=0.90, expected_edge=0.005)
        b = straddle_candidate.with_scores(score=0.875, confidence=0.90, expected_edge=0.005)
        result = StrategySelector(config).select([a, b], market_state)
        assert result.decision is Decision.SELECT


class TestSelectorSelection:
    def test_selects_the_highest_score(
        self, config, vertical_candidate, straddle_candidate, market_state
    ) -> None:
        good = vertical_candidate.with_scores(score=0.90, confidence=0.85, expected_edge=0.006)
        worse = straddle_candidate.with_scores(score=0.70, confidence=0.85, expected_edge=0.004)
        result = StrategySelector(config).select([worse, good], market_state)
        assert result.is_trade
        assert result.selected is good
        assert result.runner_up is worse

    def test_selection_explains_itself(self, config, vertical_candidate, market_state) -> None:
        good = vertical_candidate.with_scores(score=0.90, confidence=0.85, expected_edge=0.006)
        result = StrategySelector(config).select([good], market_state)
        assert len(result.reasons) >= 3
        assert any("scored" in r for r in result.reasons)

    def test_audit_view_is_json_safe(self, config, vertical_candidate, market_state) -> None:
        import json

        good = vertical_candidate.with_scores(score=0.90, confidence=0.85, expected_edge=0.006)
        result = StrategySelector(config).select([good], market_state)
        json.dumps(result.to_audit())

    def test_selector_never_approves(self, config, vertical_candidate, market_state) -> None:
        """The selector nominates; only the risk engine approves."""
        good = vertical_candidate.with_scores(score=0.90, confidence=0.85, expected_edge=0.006)
        result = StrategySelector(config).select([good], market_state)
        assert not hasattr(result, "approved")
        assert result.selected is not None
