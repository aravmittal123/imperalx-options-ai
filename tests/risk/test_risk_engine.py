"""Risk-engine tests (spec §35).

The risk engine is the component the whole architecture leans on, so these tests
are written adversarially: each one tries to get a trade approved that should
not be. The required cases from the spec — approved, rejected, max drawdown,
high exposure, poor liquidity, low score — are all here, plus the ones that
matter more than any of them: that a rejection can never carry a tradeable size,
and that a failure *inside* the engine fails closed.
"""

from __future__ import annotations

import pytest

from imperalx.config import AppConfig, load_config
from imperalx.data.schemas import PortfolioState
from imperalx.errors import RiskVetoError
from imperalx.risk.engine import RiskEngine
from imperalx.risk.veto import RiskCheck, RiskDecision, Severity, assert_approved


@pytest.fixture
def engine(config: AppConfig) -> RiskEngine:
    return RiskEngine(config)


# ---------------------------------------------------------------------------
# The happy path
# ---------------------------------------------------------------------------


class TestApproval:
    def test_a_sound_candidate_is_approved(self, engine, vertical_candidate, market_state):
        decision = engine.evaluate(vertical_candidate, market_state)
        assert decision.approved, decision.reasons
        assert decision.max_position_size >= 1
        assert decision.risk_score > 0

    def test_approval_records_every_check_it_ran(self, engine, vertical_candidate, market_state):
        decision = engine.evaluate(vertical_candidate, market_state)
        names = {c.name for c in decision.checks}
        for expected in (
            "defined_risk",
            "naked_short_options",
            "max_legs",
            "dte_window",
            "min_strategy_score",
            "min_confidence",
            "expected_edge",
            "liquidity_score",
            "portfolio_exposure",
            "max_open_positions",
        ):
            assert expected in names, f"{expected} was never evaluated"

    def test_size_respects_the_risk_budget(self, engine, vertical_candidate, market_state):
        decision = engine.evaluate(vertical_candidate, market_state)
        equity = market_state.portfolio.equity
        risked = vertical_candidate.max_loss * decision.max_position_size
        assert risked <= engine.cfg.max_risk_per_trade * equity + vertical_candidate.max_loss

    def test_larger_equity_permits_a_larger_position(
        self, engine, vertical_candidate, market_state
    ):
        small = engine.evaluate(vertical_candidate, market_state)
        rich_state = market_state.model_copy(
            update={
                "portfolio": market_state.portfolio.model_copy(
                    update={"equity": 1_000_000.0, "peak_equity": 1_000_000.0}
                )
            }
        )
        large = engine.evaluate(vertical_candidate, rich_state)
        assert large.max_position_size > small.max_position_size


# ---------------------------------------------------------------------------
# Structural vetoes
# ---------------------------------------------------------------------------


class TestStructuralVeto:
    def test_naked_short_is_always_rejected(self, engine, naked_candidate, market_state):
        """The single most important veto. The candidate is deliberately given a
        perfect score, perfect liquidity and a large positive edge — none of it
        should matter."""
        decision = engine.evaluate(naked_candidate, market_state)
        assert not decision.approved
        assert decision.max_position_size == 0
        blocked = {c.name for c in decision.blocking_checks}
        assert "defined_risk" in blocked or "naked_short_options" in blocked

    def test_expiry_before_a_known_event_is_rejected(
        self, engine, vertical_candidate, market_state, event
    ):
        late_event = event.model_copy(
            update={"event_timestamp": event.event_timestamp.replace(year=2025, month=6, day=1)}
        )
        state = market_state.model_copy(update={"event": late_event})
        decision = engine.evaluate(vertical_candidate, state)
        assert not decision.approved
        assert any(c.name == "expiry_before_event" for c in decision.blocking_checks)

    def test_too_many_legs_is_rejected(self, engine, market_state, regime_state):
        from imperalx.data.schemas import OptionRight, OrderSide
        from imperalx.strategies.models import build_candidate
        from tests.conftest import make_leg

        legs = [
            make_leg(95.0, OptionRight.PUT, OrderSide.BUY, 1.0),
            make_leg(98.0, OptionRight.PUT, OrderSide.SELL, 2.0),
            make_leg(102.0, OptionRight.CALL, OrderSide.SELL, 2.0),
            make_leg(105.0, OptionRight.CALL, OrderSide.BUY, 1.0),
            make_leg(110.0, OptionRight.CALL, OrderSide.BUY, 0.5),
        ]
        candidate = build_candidate(
            strategy="five_legs",
            symbol="TEST",
            asof=market_state.asof,
            expiration=legs[0].expiration,
            direction="neutral",
            legs=legs,
            spot=100.0,
            regime=regime_state,
            score=0.9,
            confidence=0.9,
            expected_edge=0.01,
            liquidity_score=0.9,
        )
        decision = engine.evaluate(candidate, market_state)
        assert not decision.approved
        assert any(c.name == "max_legs" for c in decision.blocking_checks)


# ---------------------------------------------------------------------------
# Quality vetoes
# ---------------------------------------------------------------------------


class TestQualityVeto:
    def test_low_score_is_rejected(self, engine, vertical_candidate, market_state):
        weak = vertical_candidate.with_scores(score=0.40)
        decision = engine.evaluate(weak, market_state)
        assert not decision.approved
        assert any(c.name == "min_strategy_score" for c in decision.blocking_checks)

    def test_low_confidence_is_rejected(self, engine, vertical_candidate, market_state):
        unsure = vertical_candidate.with_scores(confidence=0.20)
        decision = engine.evaluate(unsure, market_state)
        assert not decision.approved
        assert any(c.name == "min_confidence" for c in decision.blocking_checks)

    def test_negative_expected_edge_is_rejected(self, engine, vertical_candidate, market_state):
        losing = vertical_candidate.with_scores(expected_edge=-0.002)
        decision = engine.evaluate(losing, market_state)
        assert not decision.approved
        assert any(c.name == "expected_edge" for c in decision.blocking_checks)

    def test_poor_reward_to_risk_is_rejected(self, engine, market_state, regime_state):
        """A spread paying 4.50 for a 5-wide structure risks 4.50 to make 0.50."""
        from imperalx.data.schemas import OptionRight, OrderSide
        from imperalx.strategies.models import build_candidate
        from tests.conftest import make_leg

        legs = [
            make_leg(100.0, OptionRight.CALL, OrderSide.BUY, 5.00),
            make_leg(105.0, OptionRight.CALL, OrderSide.SELL, 0.50),
        ]
        candidate = build_candidate(
            strategy="bad_vertical",
            symbol="TEST",
            asof=market_state.asof,
            expiration=legs[0].expiration,
            direction="bullish",
            legs=legs,
            spot=100.0,
            regime=regime_state,
            score=0.9,
            confidence=0.9,
            expected_edge=0.01,
            liquidity_score=0.9,
        )
        decision = engine.evaluate(candidate, market_state)
        assert not decision.approved
        assert any(c.name == "cost_to_max_profit" for c in decision.blocking_checks)


# ---------------------------------------------------------------------------
# Liquidity
# ---------------------------------------------------------------------------


class TestLiquidityVeto:
    def test_low_liquidity_score_is_rejected(self, engine, vertical_candidate, market_state):
        illiquid = vertical_candidate.with_scores(liquidity_score=0.10)
        decision = engine.evaluate(illiquid, market_state)
        assert not decision.approved
        assert any(c.name == "liquidity_score" for c in decision.blocking_checks)

    def test_wide_spreads_are_rejected(
        self, engine, vertical_candidate, market_state, illiquid_chain
    ):
        state = market_state.model_copy(update={"chain": illiquid_chain})
        decision = engine.evaluate(vertical_candidate, state)
        assert not decision.approved
        blocked = {c.name for c in decision.blocking_checks}
        assert blocked & {"bid_ask_spread", "open_interest"}

    def test_size_is_capped_by_open_interest(self, engine, vertical_candidate, market_state):
        """A position must never exceed a small fraction of the contract's own market."""
        thin = tuple(
            c.model_copy(update={"open_interest": 40}) for c in market_state.chain.contracts
        )
        state = market_state.model_copy(
            update={"chain": market_state.chain.model_copy(update={"contracts": thin})}
        )
        decision = engine.evaluate(vertical_candidate, state)
        # Either vetoed on open interest, or sized down to respect it.
        if decision.approved:
            assert (
                decision.max_position_size
                <= 40 * engine.cfg.liquidity.max_size_vs_open_interest + 1
            )


# ---------------------------------------------------------------------------
# Drawdown
# ---------------------------------------------------------------------------


class TestDrawdownVeto:
    def _state_at_drawdown(self, market_state, drawdown: float):
        peak = 100_000.0
        equity = peak * (1 - drawdown)
        return market_state.model_copy(
            update={
                "portfolio": PortfolioState(
                    asof=market_state.asof,
                    equity=equity,
                    cash=equity,
                    peak_equity=peak,
                    start_of_day_equity=equity,
                )
            }
        )

    def test_max_drawdown_halts_trading(self, engine, vertical_candidate, market_state):
        state = self._state_at_drawdown(market_state, 0.12)
        decision = engine.evaluate(vertical_candidate, state)
        assert not decision.approved
        assert any("drawdown" in c.name for c in decision.blocking_checks)

    def test_drawdown_ladder_reduces_size_before_halting(
        self, engine, vertical_candidate, market_state
    ):
        healthy = engine.evaluate(vertical_candidate, self._state_at_drawdown(market_state, 0.0))
        derisked = engine.evaluate(vertical_candidate, self._state_at_drawdown(market_state, 0.05))
        assert healthy.approved
        if derisked.approved:
            assert derisked.max_position_size <= healthy.max_position_size
            assert any(c.name == "drawdown_ladder" for c in derisked.reductions)

    def test_daily_loss_limit_halts_trading(self, engine, vertical_candidate, market_state):
        state = market_state.model_copy(
            update={
                "portfolio": PortfolioState(
                    asof=market_state.asof,
                    equity=95_000.0,
                    cash=95_000.0,
                    peak_equity=100_000.0,
                    start_of_day_equity=100_000.0,
                )
            }
        )
        decision = engine.evaluate(vertical_candidate, state)
        assert not decision.approved
        assert any(c.name == "daily_loss_limit" for c in decision.blocking_checks)


# ---------------------------------------------------------------------------
# Exposure and concentration
# ---------------------------------------------------------------------------


class TestExposureVeto:
    def _with_exposure(self, market_state, gross: float, positions: int = 3):
        return market_state.model_copy(
            update={
                "portfolio": PortfolioState(
                    asof=market_state.asof,
                    equity=100_000.0,
                    cash=50_000.0,
                    peak_equity=100_000.0,
                    start_of_day_equity=100_000.0,
                    open_positions=positions,
                    gross_exposure=gross,
                )
            }
        )

    def test_exposure_limit_is_enforced(self, engine, vertical_candidate, market_state):
        """20% of 100k is 20,000; 19,950 + a 100 max-loss trade exceeds it."""
        decision = engine.evaluate(vertical_candidate, self._with_exposure(market_state, 19_950.0))
        assert not decision.approved
        assert any(
            c.name in ("portfolio_exposure", "correlated_exposure")
            for c in decision.blocking_checks
        )

    def test_exposure_exactly_at_the_limit_is_allowed(
        self, engine, vertical_candidate, market_state
    ):
        """The limit is a ceiling, not a strict inequality: landing exactly on
        20.0% is permitted, and 1 cent past it is not. Pinning the boundary
        keeps a later refactor from quietly shifting it."""
        at_limit = engine.evaluate(vertical_candidate, self._with_exposure(market_state, 19_900.0))
        just_over = engine.evaluate(
            vertical_candidate, self._with_exposure(market_state, 19_900.01)
        )
        assert at_limit.approved
        assert not just_over.approved

    def test_symbol_concentration_is_enforced(self, engine, vertical_candidate, market_state):
        state = market_state.model_copy(
            update={
                "portfolio": PortfolioState(
                    asof=market_state.asof,
                    equity=100_000.0,
                    cash=90_000.0,
                    peak_equity=100_000.0,
                    start_of_day_equity=100_000.0,
                    open_positions=1,
                    gross_exposure=500.0,
                    positions_by_symbol={"TEST": 1},
                )
            }
        )
        decision = engine.evaluate(vertical_candidate, state)
        assert not decision.approved
        assert any(c.name == "symbol_concentration" for c in decision.blocking_checks)

    def test_max_open_positions_is_enforced(self, engine, vertical_candidate, market_state):
        state = market_state.model_copy(
            update={
                "portfolio": PortfolioState(
                    asof=market_state.asof,
                    equity=100_000.0,
                    cash=90_000.0,
                    peak_equity=100_000.0,
                    start_of_day_equity=100_000.0,
                    open_positions=8,
                    gross_exposure=1_000.0,
                )
            }
        )
        decision = engine.evaluate(vertical_candidate, state)
        assert not decision.approved
        assert any(c.name == "max_open_positions" for c in decision.blocking_checks)


# ---------------------------------------------------------------------------
# The veto contract itself
# ---------------------------------------------------------------------------


class TestVetoContract:
    def test_a_rejection_can_never_carry_a_size(self) -> None:
        """Even if a caller constructs one incorrectly, the invariant holds."""
        decision = RiskDecision(approved=False, reasons=("nope",), max_position_size=99)
        assert decision.max_position_size == 0

    def test_assert_approved_rejects_a_veto(self) -> None:
        decision = RiskDecision(approved=False, reasons=("exposure",), strategy="x", symbol="Y")
        with pytest.raises(RiskVetoError, match="rejected"):
            assert_approved(decision)

    def test_assert_approved_rejects_a_missing_decision(self) -> None:
        """No risk decision must be treated exactly like a rejection."""
        with pytest.raises(RiskVetoError, match="no risk decision"):
            assert_approved(None)

    def test_assert_approved_rejects_zero_size(self) -> None:
        decision = RiskDecision(approved=True, max_position_size=0)
        with pytest.raises(RiskVetoError, match="zero contracts"):
            assert_approved(decision)

    def test_assert_approved_passes_a_real_approval(self) -> None:
        decision = RiskDecision(approved=True, max_position_size=3, strategy="x")
        assert assert_approved(decision) is decision

    def test_engine_fails_closed_on_an_internal_error(self, engine, market_state, monkeypatch):
        """If the engine itself breaks, the answer is 'no', not an exception."""
        import imperalx.risk.limits as limits_module

        def explode(*args, **kwargs):
            raise RuntimeError("simulated internal failure")

        monkeypatch.setattr(limits_module, "evaluate_structural", explode)
        from imperalx.risk.engine import RiskEngine as Engine

        fresh = Engine(engine.config)
        decision = fresh.evaluate(
            market_state.chain and _dummy_candidate(market_state), market_state
        )
        assert not decision.approved
        assert decision.max_position_size == 0
        assert any(c.name == "risk_engine_error" for c in decision.checks)


def _dummy_candidate(market_state):
    from imperalx.data.schemas import OptionRight, OrderSide
    from imperalx.strategies.models import build_candidate
    from tests.conftest import make_leg

    legs = [
        make_leg(100.0, OptionRight.CALL, OrderSide.BUY, 3.0),
        make_leg(105.0, OptionRight.CALL, OrderSide.SELL, 2.0),
    ]
    return build_candidate(
        strategy="dummy",
        symbol="TEST",
        asof=market_state.asof,
        expiration=legs[0].expiration,
        direction="bullish",
        legs=legs,
        spot=100.0,
        regime=market_state.regime,
        score=0.9,
        confidence=0.9,
        expected_edge=0.01,
        liquidity_score=0.9,
    )


class TestRiskCheck:
    def test_block_zeroes_the_multiplier(self) -> None:
        check = RiskCheck.block("x", "no")
        assert check.blocks and check.size_multiplier == 0.0

    def test_reduce_keeps_the_trade_alive(self) -> None:
        check = RiskCheck.reduce("x", "smaller", 0.5)
        assert check.reduces and not check.blocks and check.severity is Severity.REDUCE

    def test_warn_changes_nothing(self) -> None:
        check = RiskCheck.warn("x", "heads up")
        assert not check.blocks and not check.reduces and check.size_multiplier == 1.0


def test_limits_are_all_reported(config: AppConfig) -> None:
    limits = RiskEngine(config).describe_limits()
    for group in ("per_trade", "portfolio", "drawdown", "liquidity", "quality", "structural"):
        assert group in limits and limits[group]


def test_config_change_changes_behaviour(vertical_candidate, market_state) -> None:
    """Principle 5: thresholds are configuration, not code."""
    strict = load_config("backtest", overrides={"risk": {"quality": {"min_strategy_score": 0.99}}})
    decision = RiskEngine(strict).evaluate(vertical_candidate, market_state)
    assert not decision.approved
    assert any(c.name == "min_strategy_score" for c in decision.blocking_checks)
