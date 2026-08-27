"""Implied-volatility term structure.

The shape of IV across expirations is one of the cleanest regime signals
available:

* **Contango** (far > near) is the calm-market default. Front-month premium is
  relatively cheap; calendar-type and long-dated structures are less penalised.
* **Backwardation** (near > far) means the market is pricing a near-term shock —
  an earnings date, a macro print, an unfolding stress event. Buying front-month
  premium here means paying for the event, which is precisely when a long
  straddle can be right about direction and still lose.

The classification threshold is configurable; nothing here hard-codes what
"steep" means.
"""

from __future__ import annotations

from datetime import date
from typing import Literal

from imperalx.config import TermStructureConfig

TermState = Literal["contango", "backwardation", "flat", "unknown"]


def slope(iv_curve: dict[date, float], asof: date, cfg: TermStructureConfig) -> float | None:
    """``far_iv - near_iv`` using the configured DTE buckets.

    ``None`` when either bucket is empty — the honest answer for a chain that
    only has one expiration listed.
    """
    near = [(exp, iv) for exp, iv in iv_curve.items() if 0 < (exp - asof).days <= cfg.near_dte_max]
    far = [(exp, iv) for exp, iv in iv_curve.items() if (exp - asof).days >= cfg.far_dte_min]
    if not near or not far:
        return None
    near_iv = sum(iv for _, iv in near) / len(near)
    far_iv = sum(iv for _, iv in far) / len(far)
    return far_iv - near_iv


def classify(slope_value: float | None, cfg: TermStructureConfig) -> TermState:
    if slope_value is None:
        return "unknown"
    if slope_value > cfg.contango_threshold:
        return "contango"
    if slope_value < -cfg.contango_threshold:
        return "backwardation"
    return "flat"


def normalized_slope(
    iv_curve: dict[date, float], asof: date, cfg: TermStructureConfig
) -> float | None:
    """Slope divided by the near-term IV level, so it is comparable across
    symbols with very different absolute volatility."""
    s = slope(iv_curve, asof, cfg)
    if s is None:
        return None
    near = [iv for exp, iv in iv_curve.items() if 0 < (exp - asof).days <= cfg.near_dte_max]
    if not near:
        return None
    level = sum(near) / len(near)
    return s / level if level > 0 else None


def front_month_premium(
    iv_curve: dict[date, float], asof: date, cfg: TermStructureConfig
) -> float | None:
    """How much richer the front month is than the back — the inverse of slope.

    Positive values mean event premium is concentrated in the front expirations,
    which is the signal ``defined_risk_range`` uses to decide whether short
    premium is being adequately paid.
    """
    s = slope(iv_curve, asof, cfg)
    return None if s is None else -s


def curve_summary(
    iv_curve: dict[date, float], asof: date, cfg: TermStructureConfig
) -> dict[str, object]:
    s = slope(iv_curve, asof, cfg)
    return {
        "points": {exp.isoformat(): round(iv, 4) for exp, iv in sorted(iv_curve.items())},
        "slope": None if s is None else round(s, 5),
        "normalized_slope": _r(normalized_slope(iv_curve, asof, cfg)),
        "state": classify(s, cfg),
        "near_dte_max": cfg.near_dte_max,
        "far_dte_min": cfg.far_dte_min,
    }


def _r(v: float | None) -> float | None:
    return None if v is None else round(v, 5)


__all__ = [
    "TermState",
    "classify",
    "curve_summary",
    "front_month_premium",
    "normalized_slope",
    "slope",
]
