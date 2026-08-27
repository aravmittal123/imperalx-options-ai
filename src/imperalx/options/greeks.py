"""Black–Scholes–Merton pricing, Greeks and implied-volatility inversion.

This module is deliberately dependency-light and pure: given inputs it returns
numbers, with no I/O and no configuration lookups.  It is the *only* place in
ImperalX where option theoretical values are produced, which is what lets the
LLM be structurally incapable of inventing Greeks (spec §24).

Conventions
-----------
* ``S`` spot, ``K`` strike, ``T`` time to expiry **in years**, ``r`` risk-free
  rate, ``q`` continuous dividend yield, ``sigma`` annualised volatility.
* Theta is returned **per calendar day**, vega **per 1 volatility point (0.01)**
  and rho **per 1 rate point (0.01)** — the units traders actually quote.
* ``T <= 0`` degenerates to intrinsic value with zero Greeks except delta, which
  becomes the step function.  This keeps expiry-day arithmetic well defined.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

from imperalx.data.schemas import Greeks, OptionRight
from imperalx.errors import CalculationError

_SQRT_2PI = math.sqrt(2.0 * math.pi)
DAYS_PER_YEAR = 365.0
TRADING_DAYS_PER_YEAR = 252.0

MIN_SIGMA = 1e-6
MAX_SIGMA = 5.0

#: Minimum time value, as a fraction of spot, for implied volatility to be
#: identifiable. Below this the option is effectively pure intrinsic and vega is
#: numerically zero, so no volatility can be recovered from the price.
MIN_TIME_VALUE_FRACTION = 5e-5


def _norm_pdf(x: float) -> float:
    return math.exp(-0.5 * x * x) / _SQRT_2PI


def _norm_cdf(x: float) -> float:
    """Standard normal CDF via ``erf`` (double precision, no SciPy needed)."""
    return 0.5 * (1.0 + math.erf(x / math.sqrt(2.0)))


@dataclass(frozen=True, slots=True)
class BSInputs:
    S: float
    K: float
    T: float
    r: float
    sigma: float
    q: float = 0.0
    right: OptionRight = OptionRight.CALL

    def validate(self) -> None:
        if self.S <= 0:
            raise CalculationError("spot must be positive", S=self.S)
        if self.K <= 0:
            raise CalculationError("strike must be positive", K=self.K)
        if self.T < 0:
            raise CalculationError("time to expiry must be non-negative", T=self.T)
        if self.sigma < 0:
            raise CalculationError("volatility must be non-negative", sigma=self.sigma)


def year_fraction(days: float, *, calendar: bool = True) -> float:
    """Convert days to a year fraction. Calendar-day basis by default."""
    basis = DAYS_PER_YEAR if calendar else TRADING_DAYS_PER_YEAR
    return max(0.0, days / basis)


def _d1_d2(S: float, K: float, T: float, r: float, sigma: float, q: float) -> tuple[float, float]:
    vol_t = sigma * math.sqrt(T)
    if vol_t <= MIN_SIGMA:
        raise CalculationError("degenerate volatility*sqrt(T)", sigma=sigma, T=T)
    d1 = (math.log(S / K) + (r - q + 0.5 * sigma * sigma) * T) / vol_t
    return d1, d1 - vol_t


def price(
    S: float,
    K: float,
    T: float,
    r: float,
    sigma: float,
    right: OptionRight,
    q: float = 0.0,
) -> float:
    """Black–Scholes–Merton price of a European option."""
    inputs = BSInputs(S=S, K=K, T=T, r=r, sigma=sigma, q=q, right=right)
    inputs.validate()

    if T <= 0 or sigma <= MIN_SIGMA:
        return _intrinsic(S, K, right)

    d1, d2 = _d1_d2(S, K, T, r, sigma, q)
    disc_r = math.exp(-r * T)
    disc_q = math.exp(-q * T)
    if right is OptionRight.CALL:
        return S * disc_q * _norm_cdf(d1) - K * disc_r * _norm_cdf(d2)
    return K * disc_r * _norm_cdf(-d2) - S * disc_q * _norm_cdf(-d1)


def _intrinsic(S: float, K: float, right: OptionRight) -> float:
    return max(0.0, S - K) if right is OptionRight.CALL else max(0.0, K - S)


def greeks(
    S: float,
    K: float,
    T: float,
    r: float,
    sigma: float,
    right: OptionRight,
    q: float = 0.0,
) -> Greeks:
    """Full Greek set in trader units (theta/day, vega per vol point)."""
    inputs = BSInputs(S=S, K=K, T=T, r=r, sigma=sigma, q=q, right=right)
    inputs.validate()

    if T <= 0 or sigma <= MIN_SIGMA:
        # At expiry delta is a step function. Written as an if/else rather than a
        # nested ternary because sign errors here are silent and expensive.
        if right is OptionRight.CALL:  # noqa: SIM108
            delta = 1.0 if S > K else 0.0
        else:
            delta = -1.0 if S < K else 0.0
        return Greeks(delta=delta, gamma=0.0, theta=0.0, vega=0.0, rho=0.0)

    d1, d2 = _d1_d2(S, K, T, r, sigma, q)
    sqrt_t = math.sqrt(T)
    disc_r = math.exp(-r * T)
    disc_q = math.exp(-q * T)
    pdf_d1 = _norm_pdf(d1)

    gamma = disc_q * pdf_d1 / (S * sigma * sqrt_t)
    vega = S * disc_q * pdf_d1 * sqrt_t / 100.0

    if right is OptionRight.CALL:
        delta = disc_q * _norm_cdf(d1)
        theta_annual = (
            -(S * disc_q * pdf_d1 * sigma) / (2.0 * sqrt_t)
            - r * K * disc_r * _norm_cdf(d2)
            + q * S * disc_q * _norm_cdf(d1)
        )
        rho = K * T * disc_r * _norm_cdf(d2) / 100.0
    else:
        delta = -disc_q * _norm_cdf(-d1)
        theta_annual = (
            -(S * disc_q * pdf_d1 * sigma) / (2.0 * sqrt_t)
            + r * K * disc_r * _norm_cdf(-d2)
            - q * S * disc_q * _norm_cdf(-d1)
        )
        rho = -K * T * disc_r * _norm_cdf(-d2) / 100.0

    return Greeks(
        delta=delta,
        gamma=gamma,
        theta=theta_annual / DAYS_PER_YEAR,
        vega=vega,
        rho=rho,
    )


def implied_volatility(
    target_price: float,
    S: float,
    K: float,
    T: float,
    r: float,
    right: OptionRight,
    q: float = 0.0,
    *,
    tolerance: float = 1e-6,
    max_iterations: int = 100,
) -> float | None:
    """Invert Black–Scholes for volatility.

    Newton–Raphson with a bisection fallback (Newton alone is unreliable deep in
    or far out of the money, where vega collapses).  Returns ``None`` — never a
    fabricated number — when the price is outside the no-arbitrage bounds or the
    solver fails to converge.
    """
    if T <= 0 or target_price <= 0 or S <= 0 or K <= 0:
        return None

    intrinsic = _intrinsic(S * math.exp(-q * T), K * math.exp(-r * T), right)
    upper_bound = S * math.exp(-q * T) if right is OptionRight.CALL else K * math.exp(-r * T)
    if target_price < intrinsic - tolerance or target_price > upper_bound + tolerance:
        return None

    # Identifiability guard. Deep in- or out-of-the-money options have almost no
    # time value, so vega collapses and *many* volatilities reproduce the same
    # price to within any reasonable tolerance. A solver that returns one of them
    # is inventing a number. Refuse instead: the caller must be able to tell
    # "no usable IV" from "IV is 0.19".
    time_value = target_price - intrinsic
    if time_value < MIN_TIME_VALUE_FRACTION * S:
        return None

    # ---- Newton ----
    sigma = max(0.10, math.sqrt(2.0 * math.pi / T) * target_price / S)
    sigma = min(max(sigma, 0.01), 3.0)
    for _ in range(max_iterations):
        try:
            model = price(S, K, T, r, sigma, right, q)
            v = greeks(S, K, T, r, sigma, right, q).vega
        except CalculationError:
            break
        if v is None or v <= 1e-10:
            break
        diff = model - target_price
        if abs(diff) < tolerance:
            return sigma
        sigma -= diff / (v * 100.0)
        if not (MIN_SIGMA < sigma < MAX_SIGMA) or math.isnan(sigma):
            break

    # ---- Bisection fallback ----
    # Newton is unreliable where vega is small; bisection always converges on
    # price, so the identifiability guard above is what keeps its answer honest.
    lo, hi = MIN_SIGMA, MAX_SIGMA
    try:
        if price(S, K, T, r, hi, right, q) < target_price:
            return None
    except CalculationError:
        return None
    for _ in range(200):
        mid = 0.5 * (lo + hi)
        try:
            model = price(S, K, T, r, mid, right, q)
        except CalculationError:
            return None
        if abs(model - target_price) < tolerance:
            return mid
        if model < target_price:
            lo = mid
        else:
            hi = mid
        if hi - lo < tolerance:
            return 0.5 * (lo + hi)
    return None


def delta_to_strike(
    target_delta: float,
    S: float,
    T: float,
    r: float,
    sigma: float,
    right: OptionRight,
    q: float = 0.0,
) -> float:
    """Strike whose Black–Scholes delta equals ``target_delta`` (absolute value).

    Used by strategies that are specified in delta terms (a 30-delta strangle)
    but must be expressed in strikes to become real contracts.
    """
    target = abs(target_delta)
    if not 0.0 < target < 1.0:
        raise CalculationError("target delta must be in (0, 1)", target_delta=target_delta)
    if T <= 0 or sigma <= MIN_SIGMA:
        return S

    disc_q = math.exp(-q * T)
    # Invert N(d1) = target/disc_q  ->  d1  ->  K
    n_d1 = target / disc_q if right is OptionRight.CALL else 1.0 - target / disc_q
    n_d1 = min(max(n_d1, 1e-6), 1 - 1e-6)
    d1 = _inv_norm_cdf(n_d1)
    vol_t = sigma * math.sqrt(T)
    return S * math.exp(-d1 * vol_t + (r - q + 0.5 * sigma * sigma) * T)


def _inv_norm_cdf(p: float) -> float:
    """Acklam's rational approximation to the inverse normal CDF (~1e-9 abs)."""
    if not 0.0 < p < 1.0:
        raise CalculationError("p must be in (0, 1)", p=p)
    a = [
        -3.969683028665376e01,
        2.209460984245205e02,
        -2.759285104469687e02,
        1.383577518672690e02,
        -3.066479806614716e01,
        2.506628277459239e00,
    ]
    b = [
        -5.447609879822406e01,
        1.615858368580409e02,
        -1.556989798598866e02,
        6.680131188771972e01,
        -1.328068155288572e01,
    ]
    c = [
        -7.784894002430293e-03,
        -3.223964580411365e-01,
        -2.400758277161838e00,
        -2.549732539343734e00,
        4.374664141464968e00,
        2.938163982698783e00,
    ]
    d = [7.784695709041462e-03, 3.224671290700398e-01, 2.445134137142996e00, 3.754408661907416e00]
    p_low, p_high = 0.02425, 1 - 0.02425

    if p < p_low:
        q = math.sqrt(-2 * math.log(p))
        return (((((c[0] * q + c[1]) * q + c[2]) * q + c[3]) * q + c[4]) * q + c[5]) / (
            (((d[0] * q + d[1]) * q + d[2]) * q + d[3]) * q + 1
        )
    if p > p_high:
        q = math.sqrt(-2 * math.log(1 - p))
        return -(((((c[0] * q + c[1]) * q + c[2]) * q + c[3]) * q + c[4]) * q + c[5]) / (
            (((d[0] * q + d[1]) * q + d[2]) * q + d[3]) * q + 1
        )
    q = p - 0.5
    r_ = q * q
    return (
        (((((a[0] * r_ + a[1]) * r_ + a[2]) * r_ + a[3]) * r_ + a[4]) * r_ + a[5])
        * q
        / (((((b[0] * r_ + b[1]) * r_ + b[2]) * r_ + b[3]) * r_ + b[4]) * r_ + 1)
    )


__all__ = [
    "DAYS_PER_YEAR",
    "TRADING_DAYS_PER_YEAR",
    "delta_to_strike",
    "greeks",
    "implied_volatility",
    "price",
    "year_fraction",
]
