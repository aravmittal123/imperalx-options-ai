"""Volatility-engine tests: realized, implied, expected move, term structure, skew."""

from __future__ import annotations

import math
from datetime import UTC, datetime, timedelta

import pytest

from imperalx.data.schemas import Bar, OptionRight
from imperalx.errors import CalculationError, InsufficientDataError
from imperalx.volatility import expected_move as em
from imperalx.volatility import implied as iv_mod
from imperalx.volatility import realized as rv
from imperalx.volatility import skew as skew_mod
from imperalx.volatility import term_structure as ts


def constant_return_bars(n: int, daily_return: float, price: float = 100.0) -> list[Bar]:
    """Bars with an exactly constant daily return — realized vol must be 0."""
    out: list[Bar] = []
    for i in range(n):
        price *= 1.0 + daily_return
        out.append(
            Bar(
                symbol="T",
                timestamp=datetime(2024, 1, 2, tzinfo=UTC) + timedelta(days=i),
                open=price,
                high=price,
                low=price,
                close=price,
                volume=1000,
            )
        )
    return out


def alternating_bars(n: int, magnitude: float, price: float = 100.0) -> list[Bar]:
    """Bars alternating +m / -m, so the realized vol is analytically known."""
    out: list[Bar] = []
    for i in range(n):
        price *= (1.0 + magnitude) if i % 2 == 0 else (1.0 - magnitude)
        out.append(
            Bar(
                symbol="T",
                timestamp=datetime(2024, 1, 2, tzinfo=UTC) + timedelta(days=i),
                open=price,
                high=price * 1.005,
                low=price * 0.995,
                close=price,
                volume=1000,
            )
        )
    return out


class TestRealizedVolatility:
    def test_constant_returns_give_zero_volatility(self) -> None:
        bars = constant_return_bars(60, 0.001)
        assert rv.close_to_close(bars, 20) == pytest.approx(0.0, abs=1e-12)

    def test_annualisation_is_applied(self) -> None:
        """Daily sigma * sqrt(252) is the definition; check it directly."""
        bars = alternating_bars(80, 0.01)
        annual = rv.close_to_close(bars, 40, annualization=252)
        daily = rv.close_to_close(bars, 40, annualization=1)
        assert annual == pytest.approx(daily * math.sqrt(252))

    def test_larger_moves_give_higher_volatility(self) -> None:
        quiet = rv.close_to_close(alternating_bars(80, 0.002), 40)
        wild = rv.close_to_close(alternating_bars(80, 0.02), 40)
        assert wild > quiet * 5

    def test_insufficient_data_raises(self) -> None:
        with pytest.raises(InsufficientDataError):
            rv.close_to_close(constant_return_bars(5, 0.001), 20)

    def test_tiny_lookback_is_rejected(self) -> None:
        with pytest.raises(CalculationError):
            rv.close_to_close(constant_return_bars(60, 0.001), 2)

    @pytest.mark.parametrize("estimator", ["close_to_close", "parkinson", "garman_klass", "ewma"])
    def test_all_estimators_produce_positive_values(self, estimator: str, bars) -> None:
        value = rv.realized_volatility(bars, 30, estimator)
        assert value > 0

    def test_estimators_broadly_agree_on_the_same_series(self, bars) -> None:
        """They should differ — that is why there are four — but not by 10x."""
        values = [
            rv.realized_volatility(bars, 60, e)
            for e in ("close_to_close", "parkinson", "garman_klass", "ewma")
        ]
        assert max(values) / min(values) < 4.0

    def test_unknown_estimator_raises(self, bars) -> None:
        with pytest.raises(CalculationError, match="unknown"):
            rv.realized_volatility(bars, 20, "made_up")

    def test_term_structure_omits_impossible_lookbacks(self) -> None:
        """A lookback with too little history is omitted, never zero-filled."""
        bars = constant_return_bars(40, 0.001)
        result = rv.realized_term_structure(bars, [10, 20, 30, 250])
        assert 250 not in result
        assert {10, 20, 30} <= set(result)

    def test_ewma_rejects_bad_lambda(self, bars) -> None:
        with pytest.raises(CalculationError):
            rv.ewma(bars, 30, lam=1.5)

    def test_realized_move_measures_the_actual_move(self) -> None:
        bars = constant_return_bars(30, 0.01)
        move = rv.realized_move(bars, 10)
        assert move == pytest.approx(1.01**10 - 1, rel=1e-9)


class TestImpliedVolatility:
    def test_atm_iv_recovers_the_chain_surface(self, chain) -> None:
        from imperalx.config import ImpliedVolConfig

        cfg = ImpliedVolConfig()
        value = iv_mod.atm_implied_volatility(chain, chain.expirations[0], cfg)
        assert value is not None
        assert 0.20 < value < 0.40  # the fixture chain is built around 0.28

    def test_returns_none_when_too_few_readings(self, chain) -> None:
        from imperalx.config import ImpliedVolConfig

        cfg = ImpliedVolConfig(min_contracts_for_reading=999)
        assert iv_mod.atm_implied_volatility(chain, chain.expirations[0], cfg) is None

    def test_contract_iv_prefers_the_provider_value(self, chain) -> None:
        from imperalx.config import ImpliedVolConfig

        contract = chain.calls(chain.expirations[0])[10]
        stamped = contract.model_copy(update={"implied_volatility": 0.777})
        assert iv_mod.contract_iv(stamped, 100.0, chain.asof.date(), ImpliedVolConfig()) == 0.777

    def test_contract_iv_inverts_when_provider_omits_it(self, chain) -> None:
        from imperalx.config import ImpliedVolConfig

        contract = chain.calls(chain.expirations[0])[len(chain.calls(chain.expirations[0])) // 2]
        blank = contract.model_copy(update={"implied_volatility": None})
        result = iv_mod.contract_iv(blank, 100.0, chain.asof.date(), ImpliedVolConfig())
        assert result is not None and 0.1 < result < 0.6

    def test_unquoted_contract_gives_none(self, chain) -> None:
        from imperalx.config import ImpliedVolConfig

        contract = chain.calls(chain.expirations[0])[5]
        blank = contract.model_copy(update={"implied_volatility": None, "quote": None})
        assert iv_mod.contract_iv(blank, 100.0, chain.asof.date(), ImpliedVolConfig()) is None

    def test_straddle_price_needs_both_legs_quoted(self, chain) -> None:
        expiration = chain.expirations[0]
        assert iv_mod.straddle_price(chain, expiration) is not None

        stripped = tuple(
            c.model_copy(update={"quote": None}) if c.right is OptionRight.PUT else c
            for c in chain.contracts
        )
        assert (
            iv_mod.straddle_price(chain.model_copy(update={"contracts": stripped}), expiration)
            is None
        )

    def test_iv_rank_needs_enough_history(self) -> None:
        assert iv_mod.iv_rank(0.3, [0.2] * 5) is None
        rank = iv_mod.iv_rank(0.3, [0.1, 0.2, 0.25, 0.35, 0.4] * 8)
        assert rank is not None and 0.0 <= rank <= 1.0


class TestExpectedMove:
    def test_iv_scaled_move_is_iv_times_sqrt_t(self) -> None:
        assert em.from_iv(0.30, 365) == pytest.approx(0.30)
        assert em.from_iv(0.30, 30) == pytest.approx(0.30 * math.sqrt(30 / 365))

    def test_mean_absolute_move_is_below_one_sigma(self) -> None:
        """E|X| = sigma * sqrt(2/pi) ~ 0.798 sigma. Using 1-sigma as the hurdle
        for a long-premium trade would flatter it."""
        one_sigma = em.from_iv(0.30, 30)
        mean_abs = em.expected_absolute_move(0.30, 30)
        assert mean_abs == pytest.approx(one_sigma * math.sqrt(2 / math.pi))
        assert mean_abs < one_sigma

    def test_zero_days_gives_zero_move(self) -> None:
        assert em.from_iv(0.30, 0) == 0.0

    def test_rejects_non_positive_volatility(self) -> None:
        with pytest.raises(CalculationError):
            em.from_iv(0.0, 30)

    def test_straddle_method_applies_the_haircut(self, chain) -> None:
        from imperalx.config import ExpectedMoveConfig

        full = em.from_straddle(
            chain, chain.expirations[0], ExpectedMoveConfig(straddle_multiplier=1.0)
        )
        haircut = em.from_straddle(
            chain, chain.expirations[0], ExpectedMoveConfig(straddle_multiplier=0.85)
        )
        assert full is not None and haircut is not None
        assert haircut == pytest.approx(full * 0.85)

    def test_compute_reports_the_method_it_used(self, chain) -> None:
        from imperalx.config import ExpectedMoveConfig

        value, method = em.compute(chain, chain.expirations[0], 0.28, 30, ExpectedMoveConfig())
        assert value is not None and method == "atm_straddle"

        value2, method2 = em.compute(None, chain.expirations[0], 0.28, 30, ExpectedMoveConfig())
        assert method2 == "iv_scaled_fallback" and value2 is not None

        value3, method3 = em.compute(None, chain.expirations[0], None, 30, ExpectedMoveConfig())
        assert value3 is None and method3 == "unavailable"

    def test_move_edge_is_forecast_minus_priced(self) -> None:
        assert em.move_edge(0.08, 0.05) == pytest.approx(0.03)
        assert em.move_edge(0.04, 0.05) == pytest.approx(-0.01)


class TestTermStructure:
    def _curve(self, asof, near_iv: float, far_iv: float) -> dict:
        from datetime import date

        return {
            date.fromordinal(asof.toordinal() + 20): near_iv,
            date.fromordinal(asof.toordinal() + 60): far_iv,
        }

    def test_contango_detected(self) -> None:
        from datetime import date

        from imperalx.config import TermStructureConfig

        cfg = TermStructureConfig()
        asof = date(2025, 1, 2)
        slope = ts.slope(self._curve(asof, 0.25, 0.30), asof, cfg)
        assert slope == pytest.approx(0.05)
        assert ts.classify(slope, cfg) == "contango"

    def test_backwardation_detected(self) -> None:
        from datetime import date

        from imperalx.config import TermStructureConfig

        cfg = TermStructureConfig()
        asof = date(2025, 1, 2)
        slope = ts.slope(self._curve(asof, 0.45, 0.30), asof, cfg)
        assert slope is not None and slope < 0
        assert ts.classify(slope, cfg) == "backwardation"

    def test_flat_within_threshold(self) -> None:
        from datetime import date

        from imperalx.config import TermStructureConfig

        cfg = TermStructureConfig()
        asof = date(2025, 1, 2)
        assert ts.classify(ts.slope(self._curve(asof, 0.30, 0.305), asof, cfg), cfg) == "flat"

    def test_missing_bucket_gives_unknown(self) -> None:
        from datetime import date

        from imperalx.config import TermStructureConfig

        asof = date(2025, 1, 2)
        only_near = {date.fromordinal(asof.toordinal() + 20): 0.3}
        assert ts.slope(only_near, asof, TermStructureConfig()) is None
        assert ts.classify(None, TermStructureConfig()) == "unknown"


class TestSkew:
    def test_put_skew_detected_on_a_skewed_chain(self, chain) -> None:
        from imperalx.config import ImpliedVolConfig, SkewConfig

        reading = skew_mod.measure(chain, chain.expirations[0], SkewConfig(), ImpliedVolConfig())
        assert reading.value is not None
        assert reading.state == "put_skew"  # the fixture chain has a put skew
        assert reading.method == "25_delta"

    def test_falls_back_to_strike_band_without_deltas(self, chain) -> None:
        from imperalx.config import ImpliedVolConfig, SkewConfig
        from imperalx.data.schemas import Greeks

        stripped = tuple(c.model_copy(update={"greeks": Greeks()}) for c in chain.contracts)
        reading = skew_mod.measure(
            chain.model_copy(update={"contracts": stripped}),
            chain.expirations[0],
            SkewConfig(),
            ImpliedVolConfig(),
        )
        assert reading.method in ("strike_band", "unavailable")

    def test_normalized_skew_is_relative_to_atm(self, chain) -> None:
        from imperalx.config import ImpliedVolConfig, SkewConfig

        reading = skew_mod.measure(chain, chain.expirations[0], SkewConfig(), ImpliedVolConfig())
        if reading.value is not None and reading.atm_iv:
            assert reading.normalized == pytest.approx(reading.value / reading.atm_iv)


class TestVolatilityEngine:
    def test_produces_a_complete_state(self, config, bars, chain) -> None:
        from imperalx.volatility.engine import VolatilityEngine

        state = VolatilityEngine(config).analyze("TEST", chain.asof, bars, chain)
        assert state.realized_volatility is not None
        assert state.implied_volatility is not None
        assert state.expected_move_pct is not None
        assert state.iv_rv_ratio is not None

    def test_degrades_honestly_without_a_chain(self, config, bars) -> None:
        """No chain means no IV — reported as None with a note, never as zero."""
        from imperalx.volatility.engine import VolatilityEngine

        state = VolatilityEngine(config).analyze(
            "TEST", datetime(2025, 3, 14, tzinfo=UTC), bars, None
        )
        assert state.realized_volatility is not None
        assert state.implied_volatility is None
        assert state.expected_move_pct is None
        assert state.iv_rv_ratio is None
        assert any("no option chain" in note for note in state.notes)

    def test_iv_rv_ratio_arithmetic(self, config, bars, chain) -> None:
        from imperalx.volatility.engine import VolatilityEngine

        state = VolatilityEngine(config).analyze("TEST", chain.asof, bars, chain)
        assert state.iv_rv_ratio == pytest.approx(
            state.implied_volatility / state.realized_volatility
        )
        assert state.iv_rv_spread == pytest.approx(
            state.implied_volatility - state.realized_volatility
        )
