"""Black-Scholes, Greeks and implied-volatility tests.

These are the tests that matter most in the whole suite. Everything downstream —
expected move, candidate payoffs, position sizing, the risk gate — is computed
from these numbers, so an error here is silent and systemic. The tests check
against closed-form identities (put-call parity, delta bounds, exact IV
round-trip) rather than against recorded outputs, so they would catch a
regression that merely changed the answer consistently.
"""

from __future__ import annotations

import math

import pytest

from imperalx.data.schemas import OptionRight
from imperalx.errors import CalculationError
from imperalx.options.greeks import (
    MIN_TIME_VALUE_FRACTION,
    delta_to_strike,
    greeks,
    implied_volatility,
    price,
    year_fraction,
)

R = 0.043
Q = 0.0


class TestPricing:
    def test_put_call_parity_holds_exactly(self) -> None:
        """C - P = S*e^(-qT) - K*e^(-rT). Any pricing bug breaks this."""
        for S, K, T, sigma in [
            (100, 100, 30 / 365, 0.25),
            (100, 90, 60 / 365, 0.40),
            (250, 275, 7 / 365, 0.18),
            (55.5, 50, 180 / 365, 0.65),
        ]:
            call = price(S, K, T, R, sigma, OptionRight.CALL)
            put = price(S, K, T, R, sigma, OptionRight.PUT)
            expected = S * math.exp(-Q * T) - K * math.exp(-R * T)
            assert call - put == pytest.approx(expected, abs=1e-9)

    def test_price_respects_european_no_arbitrage_bounds(self) -> None:
        """European lower bounds are S - K*e^(-rT) for a call and K*e^(-rT) - S
        for a put — *not* undiscounted intrinsic. A European put legitimately
        trades below its intrinsic value when deep in the money, which is why
        this bound and not `max(0, K - S)` is the right assertion."""
        T = 30 / 365
        discounted_strike = 100 * math.exp(-R * T)
        assert price(110, 100, T, R, 0.25, OptionRight.CALL) >= 110 - discounted_strike - 1e-9
        assert price(90, 100, T, R, 0.25, OptionRight.PUT) >= discounted_strike - 90 - 1e-9
        assert price(90, 100, T, R, 0.25, OptionRight.PUT) < 10.0  # below undiscounted intrinsic

    def test_price_increases_with_volatility(self) -> None:
        prices = [
            price(100, 100, 30 / 365, R, s, OptionRight.CALL) for s in (0.10, 0.20, 0.40, 0.80)
        ]
        assert prices == sorted(prices)

    def test_price_increases_with_time(self) -> None:
        prices = [price(100, 100, d / 365, R, 0.30, OptionRight.CALL) for d in (7, 30, 90, 365)]
        assert prices == sorted(prices)

    def test_expiry_degenerates_to_intrinsic(self) -> None:
        assert price(110, 100, 0, R, 0.3, OptionRight.CALL) == 10.0
        assert price(95, 100, 0, R, 0.3, OptionRight.PUT) == 5.0
        assert price(90, 100, 0, R, 0.3, OptionRight.CALL) == 0.0

    def test_rejects_invalid_inputs(self) -> None:
        with pytest.raises(CalculationError):
            price(0, 100, 0.1, R, 0.3, OptionRight.CALL)
        with pytest.raises(CalculationError):
            price(100, -5, 0.1, R, 0.3, OptionRight.CALL)
        with pytest.raises(CalculationError):
            price(100, 100, -0.1, R, 0.3, OptionRight.CALL)


class TestGreeks:
    def test_call_delta_within_zero_and_one(self) -> None:
        for K in (60, 80, 100, 120, 150):
            d = greeks(100, K, 30 / 365, R, 0.3, OptionRight.CALL).delta
            assert d is not None and 0.0 <= d <= 1.0

    def test_put_delta_within_minus_one_and_zero(self) -> None:
        for K in (60, 80, 100, 120, 150):
            d = greeks(100, K, 30 / 365, R, 0.3, OptionRight.PUT).delta
            assert d is not None and -1.0 <= d <= 0.0

    def test_delta_parity(self) -> None:
        """call delta - put delta = e^(-qT) = 1 with no dividend."""
        c = greeks(100, 100, 30 / 365, R, 0.3, OptionRight.CALL).delta
        p = greeks(100, 100, 30 / 365, R, 0.3, OptionRight.PUT).delta
        assert c is not None and p is not None
        assert c - p == pytest.approx(1.0, abs=1e-9)

    def test_gamma_and_vega_are_positive_and_right_agnostic(self) -> None:
        call = greeks(100, 100, 30 / 365, R, 0.3, OptionRight.CALL)
        put = greeks(100, 100, 30 / 365, R, 0.3, OptionRight.PUT)
        assert call.gamma is not None and call.gamma > 0
        assert call.vega is not None and call.vega > 0
        assert call.gamma == pytest.approx(put.gamma, rel=1e-12)
        assert call.vega == pytest.approx(put.vega, rel=1e-12)

    def test_long_option_theta_is_negative(self) -> None:
        assert (greeks(100, 100, 30 / 365, R, 0.3, OptionRight.CALL).theta or 0) < 0
        assert (greeks(100, 100, 30 / 365, R, 0.3, OptionRight.PUT).theta or 0) < 0

    def test_gamma_peaks_at_the_money(self) -> None:
        atm = greeks(100, 100, 30 / 365, R, 0.3, OptionRight.CALL).gamma or 0
        otm = greeks(100, 120, 30 / 365, R, 0.3, OptionRight.CALL).gamma or 0
        itm = greeks(100, 80, 30 / 365, R, 0.3, OptionRight.CALL).gamma or 0
        assert atm > otm and atm > itm

    def test_vega_units_are_per_volatility_point(self) -> None:
        """A 1-point IV move should change the price by roughly one vega."""
        vega = greeks(100, 100, 90 / 365, R, 0.30, OptionRight.CALL).vega or 0
        delta_price = price(100, 100, 90 / 365, R, 0.31, OptionRight.CALL) - price(
            100, 100, 90 / 365, R, 0.30, OptionRight.CALL
        )
        assert vega == pytest.approx(delta_price, rel=0.02)

    def test_theta_units_are_per_day(self) -> None:
        theta = greeks(100, 100, 90 / 365, R, 0.30, OptionRight.CALL).theta or 0
        decay = price(100, 100, 89 / 365, R, 0.30, OptionRight.CALL) - price(
            100, 100, 90 / 365, R, 0.30, OptionRight.CALL
        )
        assert theta == pytest.approx(decay, rel=0.05)

    def test_expiry_delta_is_a_step_function(self) -> None:
        assert greeks(110, 100, 0, R, 0.3, OptionRight.CALL).delta == 1.0
        assert greeks(90, 100, 0, R, 0.3, OptionRight.CALL).delta == 0.0
        assert greeks(90, 100, 0, R, 0.3, OptionRight.PUT).delta == -1.0


class TestImpliedVolatility:
    @pytest.mark.parametrize("sigma", [0.08, 0.15, 0.25, 0.50, 1.20])
    @pytest.mark.parametrize("K", [70, 90, 100, 110, 140])
    @pytest.mark.parametrize("right", [OptionRight.CALL, OptionRight.PUT])
    def test_round_trips_exactly_where_identifiable(
        self, sigma: float, K: float, right: OptionRight
    ) -> None:
        """Wherever vega is meaningful, IV must round-trip to 1e-4.

        Where it is not — deep ITM/OTM, where the price is pure intrinsic and
        many volatilities give the same price — the solver must return None
        rather than pick one. Both halves are asserted here.
        """
        T = 45 / 365
        S = 100.0
        target = price(S, K, T, R, sigma, right)
        recovered = implied_volatility(target, S, K, T, R, right)

        intrinsic = (
            max(0.0, S - K * math.exp(-R * T))
            if right is OptionRight.CALL
            else max(0.0, K * math.exp(-R * T) - S)
        )
        time_value = target - intrinsic

        if time_value < MIN_TIME_VALUE_FRACTION * S:
            # Economically negligible time value: an option worth this little
            # would never clear the liquidity gate anyway, and its price carries
            # no volatility information.
            assert recovered is None, (
                f"solver returned {recovered} for an option with {time_value:.2e} "
                f"of time value — that number would be invented"
            )
            return

        assert recovered is not None
        assert recovered == pytest.approx(sigma, abs=1e-4)

    def test_returns_none_below_intrinsic(self) -> None:
        """A price below intrinsic is an arbitrage, not a volatility."""
        assert implied_volatility(1.0, 120, 100, 30 / 365, R, OptionRight.CALL) is None

    def test_returns_none_above_upper_bound(self) -> None:
        assert implied_volatility(500.0, 100, 100, 30 / 365, R, OptionRight.CALL) is None

    def test_returns_none_for_degenerate_inputs(self) -> None:
        assert implied_volatility(5.0, 100, 100, 0, R, OptionRight.CALL) is None
        assert implied_volatility(0.0, 100, 100, 0.1, R, OptionRight.CALL) is None

    def test_never_fabricates_a_number(self) -> None:
        """The contract that matters: failure is None, never a plausible guess."""
        assert implied_volatility(-1.0, 100, 100, 30 / 365, R, OptionRight.CALL) is None

    def test_refuses_deep_itm_where_iv_is_unidentifiable(self) -> None:
        """A 70-strike call with spot 100 and 45 days is nearly pure intrinsic.
        Many volatilities reproduce its price, so no volatility is *the* answer."""
        T = 45 / 365
        target = price(100, 70, T, R, 0.08, OptionRight.CALL)
        assert implied_volatility(target, 100, 70, T, R, OptionRight.CALL) is None


class TestDeltaToStrike:
    @pytest.mark.parametrize("target", [0.10, 0.25, 0.30, 0.45])
    @pytest.mark.parametrize("right", [OptionRight.CALL, OptionRight.PUT])
    def test_strike_has_the_requested_delta(self, target: float, right: OptionRight) -> None:
        T, sigma = 30 / 365, 0.30
        strike = delta_to_strike(target, 100, T, R, sigma, right)
        actual = greeks(100, strike, T, R, sigma, right).delta
        assert actual is not None
        assert abs(actual) == pytest.approx(target, abs=1e-4)

    def test_call_strikes_rise_as_delta_falls(self) -> None:
        strikes = [
            delta_to_strike(d, 100, 30 / 365, R, 0.3, OptionRight.CALL) for d in (0.45, 0.30, 0.15)
        ]
        assert strikes == sorted(strikes)

    def test_put_strikes_fall_as_delta_falls(self) -> None:
        strikes = [
            delta_to_strike(d, 100, 30 / 365, R, 0.3, OptionRight.PUT) for d in (0.45, 0.30, 0.15)
        ]
        assert strikes == sorted(strikes, reverse=True)

    def test_rejects_out_of_range_delta(self) -> None:
        for bad in (0.0, 1.0, 1.5, -1.5):
            with pytest.raises(CalculationError):
                delta_to_strike(bad, 100, 0.1, R, 0.3, OptionRight.CALL)

    def test_accepts_negative_delta_as_a_magnitude(self) -> None:
        """Puts are quoted with negative deltas; -0.30 means a 30-delta put."""
        positive = delta_to_strike(0.30, 100, 30 / 365, R, 0.3, OptionRight.PUT)
        negative = delta_to_strike(-0.30, 100, 30 / 365, R, 0.3, OptionRight.PUT)
        assert positive == pytest.approx(negative)


def test_year_fraction_uses_calendar_days() -> None:
    assert year_fraction(365) == pytest.approx(1.0)
    assert year_fraction(30) == pytest.approx(30 / 365)
    assert year_fraction(-5) == 0.0
