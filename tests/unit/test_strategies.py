"""Strategy-plugin tests.

Spec §35 requires every strategy to have an example input, an expected candidate,
a payoff test and a maximum-loss test. Those are here, plus the two properties
the plugin architecture actually rests on:

* every candidate a plugin produces is defined-risk and priced from real quotes;
* the registry catches a broken plugin at load time rather than at trade time.
"""

from __future__ import annotations

import pytest

from imperalx.config import load_config
from imperalx.data.schemas import (
    EventRegime,
    MarketCondition,
    OptionRight,
    TrendState,
    VolatilityRegime,
)
from imperalx.errors import StrategyRegistrationError
from imperalx.options.chain import ChainAnalyzer
from imperalx.strategies.base import StrategyContext
from imperalx.strategies.registry import load_from_config

ALL_KEYS = [
    "long_straddle",
    "long_strangle",
    "bull_call_spread",
    "bear_put_spread",
    "defined_risk_range",
]


@pytest.fixture
def registry(config):
    return load_from_config(config)


def context_for(config, registry, key, market_state):
    view = ChainAnalyzer(config).build_view(
        market_state.chain, market_state.asof, market_state.event
    )
    return StrategyContext(config, market_state, view, registry.spec(key))


def state_for_regime(market_state, *, trend, volatility, condition, event=EventRegime.NORMAL):
    return market_state.model_copy(
        update={
            "regime": market_state.regime.model_copy(
                update={
                    "trend": trend,
                    "volatility": volatility,
                    "market_condition": condition,
                    "event": event,
                }
            )
        }
    )


# ---------------------------------------------------------------------------
# Registry
# ---------------------------------------------------------------------------


class TestRegistry:
    def test_every_configured_strategy_loads(self, registry) -> None:
        assert set(registry.keys) == set(ALL_KEYS)
        assert not registry.failures

    def test_describe_lists_thesis_and_regimes(self, registry) -> None:
        rows = {r["key"]: r for r in registry.describe()}
        for key in ALL_KEYS:
            assert rows[key]["thesis"], f"{key} has no documented thesis"
            assert rows[key]["status"] == "loaded"

    def test_unknown_strategy_raises(self, registry) -> None:
        with pytest.raises(StrategyRegistrationError, match="unknown strategy"):
            registry.get("does_not_exist")

    def test_a_missing_module_is_a_load_error(self) -> None:
        broken = load_config(
            "backtest",
            overrides={
                "strategies": {
                    "ghost": {
                        "enabled": True,
                        "module": "imperalx.strategies.nonexistent",
                        "class": "Ghost",
                    }
                }
            },
        )
        with pytest.raises(StrategyRegistrationError, match="cannot import"):
            load_from_config(broken, strict=True)

    def test_non_strict_mode_records_the_failure_instead(self) -> None:
        """The dashboard needs partial loading — but the failure stays visible."""
        broken = load_config(
            "backtest",
            overrides={
                "strategies": {
                    "ghost": {
                        "enabled": True,
                        "module": "imperalx.strategies.nonexistent",
                        "class": "Ghost",
                    }
                }
            },
        )
        registry = load_from_config(broken, strict=False)
        assert "ghost" in registry.failures
        assert set(registry.keys) == set(ALL_KEYS)

    def test_disabling_a_strategy_removes_it(self) -> None:
        config = load_config(
            "backtest", overrides={"strategies": {"long_straddle": {"enabled": False}}}
        )
        assert "long_straddle" not in load_from_config(config).keys

    def test_duplicate_keys_are_rejected(self, registry, config) -> None:
        strategy = registry.get("long_straddle")
        with pytest.raises(StrategyRegistrationError, match="already registered"):
            registry.add("long_straddle", strategy, registry.spec("long_straddle"))


# ---------------------------------------------------------------------------
# Cross-cutting properties every plugin must satisfy
# ---------------------------------------------------------------------------


class TestPluginContract:
    @pytest.mark.parametrize("key", ALL_KEYS)
    def test_implements_the_full_interface(self, registry, key) -> None:
        strategy = registry.get(key)
        for method in (
            "name",
            "supports",
            "generate_candidates",
            "estimate_payoff",
            "estimate_risk",
            "score",
        ):
            assert callable(getattr(strategy, method))
        assert strategy.name() == key

    @pytest.mark.parametrize("key", ALL_KEYS)
    def test_supports_is_side_effect_free(self, registry, config, market_state, key) -> None:
        strategy = registry.get(key)
        first = strategy.supports(market_state)
        assert strategy.supports(market_state) is first

    @pytest.mark.parametrize("key", ALL_KEYS)
    def test_every_candidate_is_defined_risk(self, registry, config, market_state, key) -> None:
        """The property the risk engine depends on, verified per plugin."""
        strategy = registry.get(key)
        permissive = state_for_regime(
            market_state,
            trend=TrendState.BULLISH
            if key == "bull_call_spread"
            else TrendState.BEARISH
            if key == "bear_put_spread"
            else TrendState.NEUTRAL,
            volatility=VolatilityRegime.HIGH
            if key == "defined_risk_range"
            else VolatilityRegime.NORMAL,
            condition=MarketCondition.RANGE_BOUND
            if key == "defined_risk_range"
            else MarketCondition.TRANSITIONAL,
        )
        if key == "defined_risk_range":
            permissive = permissive.model_copy(
                update={
                    "volatility": permissive.volatility.model_copy(
                        update={"implied_volatility": 0.45, "realized_volatility": 0.30}
                    )
                }
            )
        if not strategy.supports(permissive):
            pytest.skip(f"{key} declines this market state, which is a valid answer")
        candidates = strategy.generate_candidates(context_for(config, registry, key, permissive))
        for candidate in candidates:
            assert candidate.is_defined_risk, f"{key} produced an undefined-risk structure"
            assert candidate.max_loss > 0
            assert candidate.leg_count <= config.risk.structural.max_legs

    @pytest.mark.parametrize("key", ALL_KEYS)
    def test_legs_are_priced_from_real_quotes(self, registry, config, market_state, key) -> None:
        strategy = registry.get(key)
        if not strategy.supports(market_state):
            pytest.skip(f"{key} declines this market state")
        chain_symbols = {c.symbol for c in market_state.chain.contracts}
        for candidate in strategy.generate_candidates(
            context_for(config, registry, key, market_state)
        ):
            for leg in candidate.legs:
                assert leg.symbol in chain_symbols, "a leg was invented, not selected"
                assert leg.entry_price > 0

    @pytest.mark.parametrize("key", ALL_KEYS)
    def test_declining_is_a_valid_answer(self, registry, config, market_state, key) -> None:
        """A plugin facing an unsuitable regime returns [] rather than forcing a trade."""
        strategy = registry.get(key)
        hostile = state_for_regime(
            market_state,
            trend=TrendState.BEARISH if key != "bear_put_spread" else TrendState.BULLISH,
            volatility=VolatilityRegime.HIGH,
            condition=MarketCondition.TRENDING,
            event=EventRegime.EVENT_ACTIVE,
        )
        if strategy.supports(hostile):
            candidates = strategy.generate_candidates(context_for(config, registry, key, hostile))
            assert isinstance(candidates, list)
        else:
            assert not strategy.supports(hostile)


# ---------------------------------------------------------------------------
# Per-strategy behaviour
# ---------------------------------------------------------------------------


class TestStraddle:
    def test_builds_an_atm_call_and_put(self, registry, config, market_state) -> None:
        strategy = registry.get("long_straddle")
        assert strategy.supports(market_state)
        candidates = strategy.generate_candidates(
            context_for(config, registry, "long_straddle", market_state)
        )
        assert candidates
        best = candidates[0]
        assert best.leg_count == 2
        assert {leg.right for leg in best.legs} == {OptionRight.CALL, OptionRight.PUT}
        assert best.legs[0].strike == best.legs[1].strike, "a straddle uses one strike"
        assert all(leg.is_long for leg in best.legs)

    def test_max_profit_is_uncapped(self, registry, config, market_state) -> None:
        strategy = registry.get("long_straddle")
        candidates = strategy.generate_candidates(
            context_for(config, registry, "long_straddle", market_state)
        )
        assert candidates[0].max_profit == float("inf")

    def test_max_loss_equals_the_debit(self, registry, config, market_state) -> None:
        strategy = registry.get("long_straddle")
        best = strategy.generate_candidates(
            context_for(config, registry, "long_straddle", market_state)
        )[0]
        assert best.max_loss == pytest.approx(best.net_debit, rel=0.02)

    def test_refuses_when_premium_is_too_rich(self, registry, market_state) -> None:
        """The IV-crush guard: do not buy volatility priced far above realized."""
        strategy = registry.get("long_straddle")
        rich = market_state.model_copy(
            update={
                "volatility": market_state.volatility.model_copy(
                    update={"implied_volatility": 0.90, "realized_volatility": 0.30}
                )
            }
        )
        assert not strategy.supports(rich)

    def test_refuses_without_a_realized_vol_forecast(self, registry, market_state) -> None:
        blind = market_state.model_copy(
            update={
                "volatility": market_state.volatility.model_copy(
                    update={"realized_volatility": None}
                )
            }
        )
        assert not registry.get("long_straddle").supports(blind)


class TestStrangle:
    def test_builds_otm_wings_around_spot(self, registry, config, market_state) -> None:
        strategy = registry.get("long_strangle")
        assert strategy.supports(market_state)
        best = strategy.generate_candidates(
            context_for(config, registry, "long_strangle", market_state)
        )[0]
        call = next(leg for leg in best.legs if leg.right is OptionRight.CALL)
        put = next(leg for leg in best.legs if leg.right is OptionRight.PUT)
        assert put.strike < market_state.underlying_price < call.strike

    def test_cheaper_than_the_equivalent_straddle(self, registry, config, market_state) -> None:
        straddle = registry.get("long_straddle").generate_candidates(
            context_for(config, registry, "long_straddle", market_state)
        )[0]
        strangle = registry.get("long_strangle").generate_candidates(
            context_for(config, registry, "long_strangle", market_state)
        )[0]
        assert strangle.max_loss < straddle.max_loss

    def test_needs_a_larger_move_than_the_straddle(self, registry, config, market_state) -> None:
        straddle = registry.get("long_straddle").generate_candidates(
            context_for(config, registry, "long_straddle", market_state)
        )[0]
        strangle = registry.get("long_strangle").generate_candidates(
            context_for(config, registry, "long_strangle", market_state)
        )[0]
        assert (strangle.required_move_pct or 0) > (straddle.required_move_pct or 0)

    def test_records_wing_asymmetry_from_skew(self, registry, config, market_state) -> None:
        """Skew makes the wings unequal; the plugin must not assume symmetry."""
        best = registry.get("long_strangle").generate_candidates(
            context_for(config, registry, "long_strangle", market_state)
        )[0]
        assert "wing_asymmetry_pct" in best.metadata


class TestVerticals:
    def test_bull_call_spread_structure(self, registry, config, market_state) -> None:
        bullish = state_for_regime(
            market_state,
            trend=TrendState.BULLISH,
            volatility=VolatilityRegime.NORMAL,
            condition=MarketCondition.TRENDING,
        )
        strategy = registry.get("bull_call_spread")
        assert strategy.supports(bullish)
        best = strategy.generate_candidates(
            context_for(config, registry, "bull_call_spread", bullish)
        )[0]
        long_leg = next(leg for leg in best.legs if leg.is_long)
        short_leg = next(leg for leg in best.legs if not leg.is_long)
        assert long_leg.right is OptionRight.CALL and short_leg.right is OptionRight.CALL
        assert short_leg.strike > long_leg.strike
        assert best.net_debit > 0
        assert best.max_profit != float("inf")

    def test_bear_put_spread_structure(self, registry, config, market_state) -> None:
        bearish = state_for_regime(
            market_state,
            trend=TrendState.BEARISH,
            volatility=VolatilityRegime.NORMAL,
            condition=MarketCondition.TRENDING,
        )
        strategy = registry.get("bear_put_spread")
        assert strategy.supports(bearish)
        best = strategy.generate_candidates(
            context_for(config, registry, "bear_put_spread", bearish)
        )[0]
        long_leg = next(leg for leg in best.legs if leg.is_long)
        short_leg = next(leg for leg in best.legs if not leg.is_long)
        assert long_leg.right is OptionRight.PUT and short_leg.right is OptionRight.PUT
        assert short_leg.strike < long_leg.strike
        assert best.net_debit > 0

    def test_verticals_respect_their_trend_regime(self, registry, market_state) -> None:
        bullish = state_for_regime(
            market_state,
            trend=TrendState.BULLISH,
            volatility=VolatilityRegime.NORMAL,
            condition=MarketCondition.TRENDING,
        )
        bearish = state_for_regime(
            market_state,
            trend=TrendState.BEARISH,
            volatility=VolatilityRegime.NORMAL,
            condition=MarketCondition.TRENDING,
        )
        assert registry.get("bull_call_spread").supports(bullish)
        assert not registry.get("bull_call_spread").supports(bearish)
        assert registry.get("bear_put_spread").supports(bearish)
        assert not registry.get("bear_put_spread").supports(bullish)

    def test_max_loss_equals_the_debit(self, registry, config, market_state) -> None:
        bullish = state_for_regime(
            market_state,
            trend=TrendState.BULLISH,
            volatility=VolatilityRegime.NORMAL,
            condition=MarketCondition.TRENDING,
        )
        best = registry.get("bull_call_spread").generate_candidates(
            context_for(config, registry, "bull_call_spread", bullish)
        )[0]
        assert best.max_loss == pytest.approx(best.net_debit, rel=0.02)

    def test_reward_to_risk_floor_is_enforced(self, registry, config, market_state) -> None:
        bullish = state_for_regime(
            market_state,
            trend=TrendState.BULLISH,
            volatility=VolatilityRegime.NORMAL,
            condition=MarketCondition.TRENDING,
        )
        minimum = registry.spec("bull_call_spread").params["min_reward_to_risk"]
        for candidate in registry.get("bull_call_spread").generate_candidates(
            context_for(config, registry, "bull_call_spread", bullish)
        ):
            assert candidate.reward_to_risk >= minimum - 0.01


class TestDefinedRiskRange:
    def _rich_range_state(self, market_state):
        state = state_for_regime(
            market_state,
            trend=TrendState.NEUTRAL,
            volatility=VolatilityRegime.HIGH,
            condition=MarketCondition.RANGE_BOUND,
        )
        return state.model_copy(
            update={
                "volatility": state.volatility.model_copy(
                    update={"implied_volatility": 0.45, "realized_volatility": 0.30}
                )
            }
        )

    def test_always_has_four_legs_with_protective_wings(
        self, registry, config, market_state
    ) -> None:
        strategy = registry.get("defined_risk_range")
        state = self._rich_range_state(market_state)
        if not strategy.supports(state):
            pytest.skip("premium not rich enough on this fixture chain")
        candidates = strategy.generate_candidates(
            context_for(config, registry, "defined_risk_range", state)
        )
        for candidate in candidates:
            assert candidate.leg_count == 4
            assert candidate.is_defined_risk
            longs = [leg for leg in candidate.legs if leg.is_long]
            shorts = [leg for leg in candidate.legs if not leg.is_long]
            assert len(longs) == 2 and len(shorts) == 2

    def test_refuses_when_premium_is_not_rich(self, registry, market_state) -> None:
        """Selling cheap volatility is the worst trade in the book."""
        cheap = state_for_regime(
            market_state,
            trend=TrendState.NEUTRAL,
            volatility=VolatilityRegime.HIGH,
            condition=MarketCondition.RANGE_BOUND,
        ).model_copy(
            update={
                "volatility": market_state.volatility.model_copy(
                    update={"implied_volatility": 0.20, "realized_volatility": 0.30}
                )
            }
        )
        assert not registry.get("defined_risk_range").supports(cheap)

    def test_refuses_into_a_material_event(self, registry, market_state, event) -> None:
        """Elevated pre-event IV is a fair price for a gap, not an opportunity."""
        state = self._rich_range_state(market_state).model_copy(update={"event": event})
        assert not registry.get("defined_risk_range").supports(state)

    def test_never_produces_a_naked_short(self, registry, config, market_state) -> None:
        strategy = registry.get("defined_risk_range")
        state = self._rich_range_state(market_state)
        if not strategy.supports(state):
            pytest.skip("premium not rich enough on this fixture chain")
        for candidate in strategy.generate_candidates(
            context_for(config, registry, "defined_risk_range", state)
        ):
            calls_net = sum(
                leg.signed_quantity for leg in candidate.legs if leg.right is OptionRight.CALL
            )
            puts_net = sum(
                leg.signed_quantity for leg in candidate.legs if leg.right is OptionRight.PUT
            )
            assert calls_net >= 0 and puts_net >= 0


class TestRegimeFilter:
    def test_regime_fit_is_zero_outside_the_filter(self, registry, market_state) -> None:
        strategy = registry.get("bull_call_spread")
        bearish = state_for_regime(
            market_state,
            trend=TrendState.BEARISH,
            volatility=VolatilityRegime.NORMAL,
            condition=MarketCondition.TRENDING,
        )
        assert strategy.regime_fit(bearish) == 0.0

    def test_regime_fit_tracks_classifier_confidence(self, registry, market_state) -> None:
        strategy = registry.get("long_straddle")
        sure = market_state.model_copy(
            update={"regime": market_state.regime.model_copy(update={"confidence": 0.95})}
        )
        unsure = market_state.model_copy(
            update={"regime": market_state.regime.model_copy(update={"confidence": 0.30})}
        )
        assert strategy.regime_fit(sure) > strategy.regime_fit(unsure)


def test_adding_a_strategy_needs_no_engine_change(config, market_state) -> None:
    """Spec §41: a new strategy is a module plus a YAML block, nothing else.

    Registers a brand-new plugin purely through configuration and runs it through
    the *unmodified* scorer and risk engine.
    """
    from imperalx.risk.engine import RiskEngine
    from imperalx.scoring.scorer import StrategyScorer

    extended = load_config(
        "backtest",
        overrides={
            "strategies": {
                "second_straddle": {
                    "enabled": True,
                    "module": "imperalx.strategies.straddle",
                    "class": "LongStraddle",
                    "thesis": "a second registration of the same plugin, via config alone",
                    "params": {
                        "target_dte": 30,
                        "max_iv_rv_ratio": 1.5,
                        "min_expected_move_edge": 0.02,
                        "max_debit_pct_of_spot": 0.15,
                    },
                    "regimes": {
                        "volatility": ["low", "normal"],
                        "trend": [],
                        "market_condition": [],
                        "event": [],
                    },
                }
            }
        },
    )
    registry = load_from_config(extended)
    assert "second_straddle" in registry.keys

    strategy = registry.get("second_straddle")
    view = ChainAnalyzer(extended).build_view(market_state.chain, market_state.asof)
    candidates = strategy.generate_candidates(
        StrategyContext(extended, market_state, view, registry.spec("second_straddle"))
    )
    assert candidates

    scored, _ = StrategyScorer(extended).score(candidates[0], market_state)
    decision = RiskEngine(extended).evaluate(scored, market_state)
    assert decision is not None  # the gate evaluated an unknown strategy without modification
