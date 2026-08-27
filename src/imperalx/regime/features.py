"""Deterministic regime features.

Every feature here is computed from bars alone, at a point in time, with no
look-ahead.  They are deliberately boring and well-understood indicators rather
than anything clever: the regime classifier's job is to be *stable and
explainable*, because every strategy's regime filter and every regime-conditional
performance bucket depends on it.  A classifier that reclassifies the same day
differently on two runs would make the entire research layer meaningless.
"""

from __future__ import annotations

import math
from collections.abc import Sequence

import numpy as np

from imperalx.data.schemas import Bar
from imperalx.errors import InsufficientDataError


def _closes(bars: Sequence[Bar]) -> np.ndarray:
    return np.array([b.close for b in bars], dtype=float)


def _require(bars: Sequence[Bar], n: int, what: str) -> None:
    if len(bars) < n:
        raise InsufficientDataError(f"insufficient bars for {what}", have=len(bars), need=n)


def sma(bars: Sequence[Bar], window: int) -> float:
    _require(bars, window, f"sma({window})")
    return float(np.mean(_closes(bars)[-window:]))


def ema(bars: Sequence[Bar], window: int) -> float:
    _require(bars, window, f"ema({window})")
    closes = _closes(bars)
    alpha = 2.0 / (window + 1.0)
    value = float(closes[-window])
    for price in closes[-window + 1 :]:
        value = alpha * float(price) + (1 - alpha) * value
    return value


def true_range(bars: Sequence[Bar]) -> np.ndarray:
    """Wilder's true range, length ``len(bars) - 1``."""
    _require(bars, 2, "true_range")
    out = []
    for prev, cur in zip(bars[:-1], bars[1:], strict=True):
        out.append(max(cur.high - cur.low, abs(cur.high - prev.close), abs(cur.low - prev.close)))
    return np.array(out, dtype=float)


def atr(bars: Sequence[Bar], window: int = 14) -> float:
    _require(bars, window + 1, f"atr({window})")
    return float(np.mean(true_range(bars)[-window:]))


def ma_spread_z(bars: Sequence[Bar], fast: int, slow: int, atr_window: int = 14) -> float:
    """``(fast MA - slow MA) / ATR`` — a volatility-normalised trend reading.

    Normalising by ATR is what makes the same threshold meaningful for a 15%-vol
    index and a 60%-vol single name.
    """
    _require(bars, max(slow, atr_window + 1), "ma_spread_z")
    fast_ma, slow_ma = sma(bars, fast), sma(bars, slow)
    a = atr(bars, atr_window)
    if a <= 0:
        return 0.0
    return (fast_ma - slow_ma) / a


def price_slope(bars: Sequence[Bar], lookback: int) -> float:
    """OLS slope of log price over ``lookback`` bars, annualised."""
    _require(bars, lookback, f"price_slope({lookback})")
    closes = _closes(bars)[-lookback:]
    if np.any(closes <= 0):
        return 0.0
    y = np.log(closes)
    x = np.arange(len(y), dtype=float)
    slope = float(np.polyfit(x, y, 1)[0])
    return slope * 252.0


def efficiency_ratio(bars: Sequence[Bar], lookback: int = 20) -> float:
    """Kaufman efficiency ratio: net move / total path length, in ``[0, 1]``.

    Near 1 means a clean directional move; near 0 means the market covered a lot
    of ground and went nowhere.  This is the cleanest trending-vs-range-bound
    discriminator available from daily bars alone.
    """
    _require(bars, lookback + 1, f"efficiency_ratio({lookback})")
    closes = _closes(bars)[-(lookback + 1) :]
    net = abs(closes[-1] - closes[0])
    path = float(np.sum(np.abs(np.diff(closes))))
    return float(net / path) if path > 0 else 0.0


def adx(bars: Sequence[Bar], window: int = 14) -> float:
    """Average Directional Index (Wilder). Higher means a stronger trend."""
    _require(bars, window * 2 + 1, f"adx({window})")
    plus_dm, minus_dm = [], []
    for prev, cur in zip(bars[:-1], bars[1:], strict=True):
        up, down = cur.high - prev.high, prev.low - cur.low
        plus_dm.append(up if (up > down and up > 0) else 0.0)
        minus_dm.append(down if (down > up and down > 0) else 0.0)

    tr = true_range(bars)
    tr_s = _wilder_smooth(tr, window)
    plus_s = _wilder_smooth(np.array(plus_dm), window)
    minus_s = _wilder_smooth(np.array(minus_dm), window)

    with np.errstate(divide="ignore", invalid="ignore"):
        plus_di = np.where(tr_s > 0, 100.0 * plus_s / tr_s, 0.0)
        minus_di = np.where(tr_s > 0, 100.0 * minus_s / tr_s, 0.0)
        denom = plus_di + minus_di
        dx = np.where(denom > 0, 100.0 * np.abs(plus_di - minus_di) / denom, 0.0)

    if len(dx) < window:
        return float(np.mean(dx)) if len(dx) else 0.0
    return float(np.mean(dx[-window:]))


def _wilder_smooth(values: np.ndarray, window: int) -> np.ndarray:
    if len(values) < window:
        return values
    out = np.empty(len(values) - window + 1)
    out[0] = float(np.sum(values[:window]))
    for i in range(1, len(out)):
        out[i] = out[i - 1] - out[i - 1] / window + float(values[window + i - 1])
    return out


def volatility_percentile(current_vol: float, history: Sequence[float]) -> float | None:
    """Where ``current_vol`` sits within its own history, in ``[0, 1]``."""
    clean = [v for v in history if v is not None and v > 0]
    if len(clean) < 30:
        return None
    return float(sum(1 for v in clean if v < current_vol) / len(clean))


def rolling_realized_vol(bars: Sequence[Bar], lookback: int, history_len: int) -> list[float]:
    """A rolling realized-vol series ending at the last bar — the history the
    volatility-regime percentile is measured against."""
    needed = lookback + history_len + 1
    _require(bars, needed, "rolling_realized_vol")
    closes = _closes(bars)
    rets = np.diff(np.log(closes))
    out = []
    for i in range(history_len):
        end = len(rets) - i
        window = rets[end - lookback : end]
        out.append(float(np.std(window, ddof=1) * math.sqrt(252)))
    return out[::-1]


def drawdown_from_high(bars: Sequence[Bar], lookback: int = 252) -> float:
    """Current fractional drawdown from the rolling high."""
    _require(bars, 2, "drawdown_from_high")
    closes = _closes(bars)[-lookback:]
    peak = float(np.max(closes))
    return float((peak - closes[-1]) / peak) if peak > 0 else 0.0


__all__ = [
    "adx",
    "atr",
    "drawdown_from_high",
    "efficiency_ratio",
    "ema",
    "ma_spread_z",
    "price_slope",
    "rolling_realized_vol",
    "sma",
    "true_range",
    "volatility_percentile",
]
