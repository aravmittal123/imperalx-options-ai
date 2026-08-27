"""Payoff-engine and strategy-candidate tests.

Spec §35 requires a payoff test and a maximum-loss test for every strategy. The
tests below check the payoff engine against hand-computed values for each
structure the library ships, because ``max_loss`` is what position sizing
divides by — an error there scales every position in the book.

The most important test in this file is
:meth:`TestDefinedRisk.test_defined_risk_is_derived_not_declared`: a strategy
plugin cannot assert that it is defined-risk, the payoff curve decides.
"""

from __future__ import annotations

import pytest

from imperalx.data.schemas import OptionRight, OrderSide
from imperalx.errors import CalculationError
from imperalx.strategies.models import analyze_payoff, build_candidate
from tests.conftest import ASOF, EXPIRATION, make_leg


class TestVerticalSpreads:
    def test_bull_call_spread_payoff(self) -> None:
        """Long 100C at 3.00, short 105C at 2.00. Debit 1.00 -> $100 per contract."""
        legs = [
            make_leg(100.0, OptionRight.CALL, OrderSide.BUY, 3.00),
            make_leg(105.0, OptionRight.CALL, OrderSide.SELL, 2.00),
        ]
        p = analyze_payoff(legs, 100.0)
        assert p.net_debit == pytest.approx(100.0)
        assert p.max_loss == pytest.approx(100.0)
        assert p.max_profit == pytest.approx(400.0)  # (5 wide - 1 debit) * 100
        assert p.break_evens[0] == pytest.approx(101.0, abs=0.05)
        assert p.is_defined_risk

    def test_bull_call_spread_at_specific_prices(self) -> None:
        legs = [
            make_leg(100.0, OptionRight.CALL, OrderSide.BUY, 3.00),
            make_leg(105.0, OptionRight.CALL, OrderSide.SELL, 2.00),
        ]
        p = analyze_payoff(legs, 100.0)
        assert p.payoff_at(95.0) == pytest.approx(-100.0, abs=1.0)  # both worthless
        assert p.payoff_at(101.0) == pytest.approx(0.0, abs=2.0)  # break-even
        assert p.payoff_at(110.0) == pytest.approx(400.0, abs=1.0)  # fully capped

    def test_bear_put_spread_payoff(self) -> None:
        """Long 100P at 3.00, short 95P at 1.50. Debit 1.50."""
        legs = [
            make_leg(100.0, OptionRight.PUT, OrderSide.BUY, 3.00),
            make_leg(95.0, OptionRight.PUT, OrderSide.SELL, 1.50),
        ]
        p = analyze_payoff(legs, 100.0)
        assert p.net_debit == pytest.approx(150.0)
        assert p.max_loss == pytest.approx(150.0)
        assert p.max_profit == pytest.approx(350.0)  # (5 - 1.5) * 100
        assert p.break_evens[0] == pytest.approx(98.5, abs=0.05)
        assert p.is_defined_risk

    def test_reward_to_risk_matches_the_structure(self) -> None:
        legs = [
            make_leg(100.0, OptionRight.CALL, OrderSide.BUY, 3.00),
            make_leg(105.0, OptionRight.CALL, OrderSide.SELL, 2.00),
        ]
        assert analyze_payoff(legs, 100.0).reward_to_risk == pytest.approx(4.0)


class TestLongPremium:
    def test_straddle_payoff(self) -> None:
        """100C at 3.20 + 100P at 2.80 = 6.00 debit, break-evens at 94 and 106."""
        legs = [
            make_leg(100.0, OptionRight.CALL, OrderSide.BUY, 3.20),
            make_leg(100.0, OptionRight.PUT, OrderSide.BUY, 2.80),
        ]
        p = analyze_payoff(legs, 100.0)
        assert p.net_debit == pytest.approx(600.0)
        assert p.max_loss == pytest.approx(600.0)
        assert p.max_profit == float("inf")
        assert len(p.break_evens) == 2
        assert p.break_evens[0] == pytest.approx(94.0, abs=0.2)
        assert p.break_evens[1] == pytest.approx(106.0, abs=0.2)
        assert p.is_defined_risk

    def test_straddle_max_loss_occurs_at_the_strike(self) -> None:
        legs = [
            make_leg(100.0, OptionRight.CALL, OrderSide.BUY, 3.20),
            make_leg(100.0, OptionRight.PUT, OrderSide.BUY, 2.80),
        ]
        p = analyze_payoff(legs, 100.0)
        assert p.payoff_at(100.0) == pytest.approx(-600.0, abs=1.0)
        assert p.payoff_at(120.0) == pytest.approx(1400.0, abs=5.0)

    def test_strangle_needs_a_larger_move_than_a_straddle(self) -> None:
        """The trade-off the strangle plugin exists to express, made concrete."""
        straddle = analyze_payoff(
            [
                make_leg(100.0, OptionRight.CALL, OrderSide.BUY, 3.20),
                make_leg(100.0, OptionRight.PUT, OrderSide.BUY, 2.80),
            ],
            100.0,
        )
        strangle = analyze_payoff(
            [
                make_leg(105.0, OptionRight.CALL, OrderSide.BUY, 1.40),
                make_leg(95.0, OptionRight.PUT, OrderSide.BUY, 1.10),
            ],
            100.0,
        )
        assert strangle.max_loss < straddle.max_loss  # cheaper
        strangle_width = strangle.break_evens[1] - strangle.break_evens[0]
        straddle_width = straddle.break_evens[1] - straddle.break_evens[0]
        assert strangle_width > straddle_width  # but needs more movement


class TestIronCondor:
    def test_condor_payoff(self) -> None:
        """Long 90P/short 95P/short 105C/long 110C for a 1.50 net credit."""
        legs = [
            make_leg(90.0, OptionRight.PUT, OrderSide.BUY, 0.50),
            make_leg(95.0, OptionRight.PUT, OrderSide.SELL, 1.50),
            make_leg(105.0, OptionRight.CALL, OrderSide.SELL, 1.60),
            make_leg(110.0, OptionRight.CALL, OrderSide.BUY, 0.60),
        ]
        p = analyze_payoff(legs, 100.0)
        assert p.net_debit == pytest.approx(-200.0)  # a credit
        assert p.max_profit == pytest.approx(200.0)  # keep the credit
        assert p.max_loss == pytest.approx(300.0)  # 5 wide - 2.00 credit
        assert p.is_defined_risk
        assert len(p.break_evens) == 2

    def test_condor_max_profit_inside_the_range(self) -> None:
        legs = [
            make_leg(90.0, OptionRight.PUT, OrderSide.BUY, 0.50),
            make_leg(95.0, OptionRight.PUT, OrderSide.SELL, 1.50),
            make_leg(105.0, OptionRight.CALL, OrderSide.SELL, 1.60),
            make_leg(110.0, OptionRight.CALL, OrderSide.BUY, 0.60),
        ]
        p = analyze_payoff(legs, 100.0)
        assert p.payoff_at(100.0) == pytest.approx(200.0, abs=1.0)
        assert p.payoff_at(85.0) == pytest.approx(-300.0, abs=2.0)
        assert p.payoff_at(120.0) == pytest.approx(-300.0, abs=2.0)


class TestDefinedRisk:
    def test_naked_short_put_is_not_defined_risk(self) -> None:
        p = analyze_payoff([make_leg(95.0, OptionRight.PUT, OrderSide.SELL, 2.00)], 100.0)
        assert not p.is_defined_risk
        assert p.unbounded_loss

    def test_naked_short_call_is_not_defined_risk(self) -> None:
        p = analyze_payoff([make_leg(105.0, OptionRight.CALL, OrderSide.SELL, 2.00)], 100.0)
        assert not p.is_defined_risk
        assert p.unbounded_loss

    def test_defined_risk_is_derived_not_declared(self) -> None:
        """A plugin cannot claim defined risk; the payoff curve decides.

        Two short calls against one long call is net short by one, and that is
        detected from leg quantities regardless of what the structure is called.
        """
        legs = [
            make_leg(105.0, OptionRight.CALL, OrderSide.BUY, 2.00, quantity=1),
            make_leg(110.0, OptionRight.CALL, OrderSide.SELL, 1.00, quantity=2),
        ]
        p = analyze_payoff(legs, 100.0)
        assert not p.is_defined_risk

    def test_covered_ratio_spread_is_defined_risk(self) -> None:
        legs = [
            make_leg(105.0, OptionRight.CALL, OrderSide.BUY, 2.00, quantity=2),
            make_leg(110.0, OptionRight.CALL, OrderSide.SELL, 1.00, quantity=2),
        ]
        assert analyze_payoff(legs, 100.0).is_defined_risk


class TestCandidateModel:
    def test_build_candidate_computes_its_own_numbers(self, regime_state) -> None:
        """The LLM cannot author max_loss: there is no parameter for it."""
        legs = [
            make_leg(100.0, OptionRight.CALL, OrderSide.BUY, 3.00),
            make_leg(105.0, OptionRight.CALL, OrderSide.SELL, 2.00),
        ]
        candidate = build_candidate(
            strategy="bull_call_spread",
            symbol="TEST",
            asof=ASOF,
            expiration=EXPIRATION,
            direction="bullish",
            legs=legs,
            spot=100.0,
            regime=regime_state,
        )
        assert candidate.max_loss == pytest.approx(100.0)
        assert candidate.max_profit == pytest.approx(400.0)
        assert candidate.is_defined_risk
        assert candidate.required_move_pct == pytest.approx(0.01, abs=0.001)

    def test_max_loss_scales_with_contracts(self, vertical_candidate) -> None:
        sized = vertical_candidate.with_size(5)
        assert sized.contracts == 5
        assert sized.total_max_loss == pytest.approx(vertical_candidate.max_loss * 5)

    def test_net_delta_and_vega(self, vertical_candidate) -> None:
        assert vertical_candidate.net_delta is not None
        assert vertical_candidate.net_vega is not None

    def test_net_greeks_are_none_when_a_leg_lacks_them(self, regime_state) -> None:
        """A partial Greek sum is worse than none — it would be acted on."""
        legs = [
            make_leg(100.0, OptionRight.CALL, OrderSide.BUY, 3.00, delta=0.55),
            make_leg(105.0, OptionRight.CALL, OrderSide.SELL, 2.00, delta=None),
        ]
        candidate = build_candidate(
            strategy="x",
            symbol="TEST",
            asof=ASOF,
            expiration=EXPIRATION,
            direction="bullish",
            legs=legs,
            spot=100.0,
            regime=regime_state,
        )
        assert candidate.net_delta is None

    def test_candidate_is_immutable(self, vertical_candidate) -> None:
        with pytest.raises(Exception):  # noqa: B017 - pydantic frozen error
            vertical_candidate.max_loss = 0.0

    def test_audit_view_is_json_safe(self, straddle_candidate) -> None:
        import json

        audit = straddle_candidate.to_audit()
        json.dumps(audit)  # must not raise
        assert audit["max_profit"] is None  # infinity is serialised as null
        assert audit["is_defined_risk"] is True

    def test_leg_cash_flow_signs(self) -> None:
        buy = make_leg(100.0, OptionRight.CALL, OrderSide.BUY, 3.00)
        sell = make_leg(100.0, OptionRight.CALL, OrderSide.SELL, 3.00)
        assert buy.cash_flow == pytest.approx(-300.0)  # paid out
        assert sell.cash_flow == pytest.approx(300.0)  # received
        assert buy.signed_quantity == 1 and sell.signed_quantity == -1


class TestPayoffErrors:
    def test_empty_structure_raises(self) -> None:
        with pytest.raises(CalculationError, match="empty structure"):
            analyze_payoff([], 100.0)

    def test_non_positive_spot_raises(self) -> None:
        with pytest.raises(CalculationError, match="spot"):
            analyze_payoff([make_leg(100.0, OptionRight.CALL, OrderSide.BUY, 1.0)], 0.0)


class TestEdgeEstimation:
    def test_positive_edge_when_forecast_exceeds_priced_move(self) -> None:
        """A straddle bought cheaply relative to the forecast must show positive edge."""
        from imperalx.strategies.edge import estimate_edge

        legs = [
            make_leg(100.0, OptionRight.CALL, OrderSide.BUY, 1.50),
            make_leg(100.0, OptionRight.PUT, OrderSide.BUY, 1.50),
        ]
        cheap = estimate_edge(legs, 100.0, forecast_vol=0.60, days=30)
        assert cheap.expected_edge > 0
        assert 0.0 <= cheap.probability_of_profit <= 1.0

    def test_negative_edge_when_premium_is_expensive(self) -> None:
        from imperalx.strategies.edge import estimate_edge

        legs = [
            make_leg(100.0, OptionRight.CALL, OrderSide.BUY, 9.00),
            make_leg(100.0, OptionRight.PUT, OrderSide.BUY, 9.00),
        ]
        expensive = estimate_edge(legs, 100.0, forecast_vol=0.15, days=30)
        assert expensive.expected_edge < 0

    def test_probabilities_are_normalised(self) -> None:
        from imperalx.strategies.edge import lognormal_grid

        _, probs = lognormal_grid(100.0, 0.30, 30)
        assert probs.sum() == pytest.approx(1.0, abs=1e-9)

    def test_regime_drift_scales_with_volatility(self) -> None:
        from imperalx.data.schemas import TrendState
        from imperalx.strategies.edge import regime_drift

        assert regime_drift(TrendState.NEUTRAL, 0.30) == 0.0
        assert regime_drift(TrendState.BULLISH, 0.30) > 0
        assert regime_drift(TrendState.BEARISH, 0.30) < 0
        assert regime_drift(TrendState.BULLISH, 0.60) > regime_drift(TrendState.BULLISH, 0.30)
