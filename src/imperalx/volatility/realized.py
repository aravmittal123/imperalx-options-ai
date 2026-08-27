"""Realized-volatility estimators.

Four estimators, because they disagree in informative ways:

``close_to_close``
    The textbook estimator. Uses only closes, so it ignores intraday range and
    understates volatility in markets that whip around and close flat.

``parkinson``
    Uses the high–low range. Roughly 5x more efficient than close-to-close for
    the same sample, but blind to gaps — which makes it a poor choice around
    earnings, exactly when gaps dominate.

``garman_klass``
    Uses the full OHLC bar. More efficient still, and the default recommendation
    for daily data, but it also assumes no drift and no jumps.

``ewma``
    Exponentially weighted (RiskMetrics ``lambda=0.94``). Reacts fastest to a
    regime change, which is why the regime classifier prefers it as a secondary
    read against the primary estimator.

All estimators return **annualised** volatility as a decimal (0.25 = 25%).
Every one of them raises :class:`InsufficientDataError` rather than returning a
number computed from too few observations.
"""

from __future__ import annotations

import math
from collections.abc import Sequence

import numpy as np

from imperalx.data.schemas import Bar
from imperalx.errors import CalculationError, InsufficientDataError

MIN_OBSERVATIONS = 5


def _closes(bars: Sequence[Bar]) -> np.ndarray:
    return np.array([b.close for b in bars], dtype=float)


def log_returns(bars: Sequence[Bar]) -> np.ndarray:
    """Log returns from consecutive closes. Length is ``len(bars) - 1``."""
    if len(bars) < 2:
        raise InsufficientDataError("need at least 2 bars for a return", have=len(bars))
    closes = _closes(bars)
    if np.any(closes <= 0):
        raise CalculationError("non-positive close price in series")
    return np.diff(np.log(closes))


def _check(bars: Sequence[Bar], lookback: int, name: str) -> Sequence[Bar]:
    if lookback < MIN_OBSERVATIONS:
        raise CalculationError(f"{name} lookback must be >= {MIN_OBSERVATIONS}", lookback=lookback)
    needed = lookback + 1
    if len(bars) < needed:
        raise InsufficientDataError(
            f"insufficient bars for {name}", have=len(bars), need=needed, lookback=lookback
        )
    return bars[-needed:]


def close_to_close(bars: Sequence[Bar], lookback: int = 20, annualization: int = 252) -> float:
    """Annualised standard deviation of log returns (sample, ddof=1)."""
    window = _check(bars, lookback, "close_to_close")
    rets = log_returns(window)
    if len(rets) < 2:
        raise InsufficientDataError("need >= 2 returns", have=len(rets))
    return float(np.std(rets, ddof=1) * math.sqrt(annualization))


def parkinson(bars: Sequence[Bar], lookback: int = 20, annualization: int = 252) -> float:
    """High–low range estimator.  ``sigma^2 = mean(ln(H/L)^2) / (4 ln 2)``."""
    window = _check(bars, lookback, "parkinson")[1:]
    ratios = np.array([math.log(b.high / b.low) if b.low > 0 else 0.0 for b in window])
    if np.all(ratios == 0):
        raise CalculationError("all high-low ranges are zero; cannot estimate parkinson vol")
    variance = float(np.mean(ratios**2) / (4.0 * math.log(2.0)))
    return math.sqrt(max(0.0, variance) * annualization)


def garman_klass(bars: Sequence[Bar], lookback: int = 20, annualization: int = 252) -> float:
    """Full-OHLC estimator.

    ``sigma^2 = mean( 0.5*ln(H/L)^2 - (2 ln2 - 1) * ln(C/O)^2 )``
    """
    window = _check(bars, lookback, "garman_klass")[1:]
    k = 2.0 * math.log(2.0) - 1.0
    terms = []
    for b in window:
        if b.low <= 0 or b.open <= 0:
            continue
        hl = math.log(b.high / b.low)
        co = math.log(b.close / b.open)
        terms.append(0.5 * hl * hl - k * co * co)
    if not terms:
        raise CalculationError("no usable bars for garman_klass")
    variance = float(np.mean(terms))
    if variance < 0:
        # Legitimate for a small sample; report it rather than silently clamping.
        raise CalculationError(
            "garman_klass produced negative variance (sample too small or bars malformed)",
            variance=variance,
            n=len(terms),
        )
    return math.sqrt(variance * annualization)


def ewma(
    bars: Sequence[Bar],
    lookback: int = 60,
    annualization: int = 252,
    lam: float = 0.94,
) -> float:
    """RiskMetrics exponentially-weighted volatility."""
    if not 0.0 < lam < 1.0:
        raise CalculationError("ewma lambda must be in (0, 1)", lam=lam)
    window = _check(bars, lookback, "ewma")
    rets = log_returns(window)
    weights = np.array([(1 - lam) * lam**i for i in range(len(rets))][::-1])
    weights /= weights.sum()
    mean = float(np.average(rets, weights=weights))
    variance = float(np.average((rets - mean) ** 2, weights=weights))
    return math.sqrt(max(0.0, variance) * annualization)


ESTIMATORS = {
    "close_to_close": close_to_close,
    "parkinson": parkinson,
    "garman_klass": garman_klass,
    "ewma": ewma,
}


def realized_volatility(
    bars: Sequence[Bar],
    lookback: int = 20,
    estimator: str = "close_to_close",
    annualization: int = 252,
    **kwargs: float,
) -> float:
    """Dispatch to the named estimator."""
    fn = ESTIMATORS.get(estimator)
    if fn is None:
        raise CalculationError(
            f"unknown realized-vol estimator '{estimator}'", supported=sorted(ESTIMATORS)
        )
    if estimator == "ewma":
        return ewma(bars, lookback, annualization, float(kwargs.get("lam", 0.94)))
    return fn(bars, lookback, annualization)  # type: ignore[operator]


def realized_term_structure(
    bars: Sequence[Bar],
    lookbacks: Sequence[int],
    estimator: str = "close_to_close",
    annualization: int = 252,
) -> dict[int, float]:
    """Realized vol at several lookbacks.

    A lookback with insufficient history is **omitted**, not zero-filled — a
    missing measurement and a measurement of zero mean very different things to
    the regime classifier.
    """
    out: dict[int, float] = {}
    for lb in sorted(lookbacks):
        try:
            out[lb] = realized_volatility(bars, lb, estimator, annualization)
        except (InsufficientDataError, CalculationError):
            continue
    return out


def volatility_of_volatility(
    bars: Sequence[Bar], lookback: int = 20, window: int = 60, annualization: int = 252
) -> float:
    """Standard deviation of a rolling realized-vol series. High values mean the
    volatility regime itself is unstable, which the risk engine treats as a
    reason to size down."""
    needed = lookback + window + 1
    if len(bars) < needed:
        raise InsufficientDataError("insufficient bars for vol-of-vol", have=len(bars), need=needed)
    series = [close_to_close(bars[: len(bars) - i], lookback, annualization) for i in range(window)]
    return float(np.std(series, ddof=1))


def realized_move(bars: Sequence[Bar], days: int) -> float:
    """Actual fractional move over the last ``days`` bars — the realised
    counterpart to the volatility engine's *expected* move, used by the feedback
    layer to score forecasts."""
    if len(bars) < days + 1:
        raise InsufficientDataError(
            "insufficient bars for realized move", have=len(bars), need=days + 1
        )
    start, end = bars[-(days + 1)].close, bars[-1].close
    if start <= 0:
        raise CalculationError("non-positive start price")
    return (end - start) / start


__all__ = [
    "ESTIMATORS",
    "close_to_close",
    "ewma",
    "garman_klass",
    "log_returns",
    "parkinson",
    "realized_move",
    "realized_term_structure",
    "realized_volatility",
    "volatility_of_volatility",
]
