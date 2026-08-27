"""Deterministic regime classifier.

Four independent dimensions, each from explicit, configurable rules:

**trend** — from the ATR-normalised fast/slow MA spread, confirmed by the slope
of log price.  When the two disagree the state is ``neutral`` and confidence
drops, rather than the spread winning by default: a market where the moving
averages have crossed but price is going sideways is genuinely neutral.

**volatility** — the *percentile* of current realized vol within its own
trailing history, not an absolute threshold.  25% vol is high for an index and
low for a small-cap biotech; a fixed cutoff would mislabel both.

**market_condition** — ADX plus the Kaufman efficiency ratio.  Requiring both to
agree for ``trending`` makes that label mean something; disagreement gives
``transitional``, which is the honest answer far more often than either extreme.

**event** — supplied by the event layer; the classifier does not re-derive it.

Confidence is the mean of the per-dimension confidences, so a day where every
signal is marginal is reported as a low-confidence classification, and the
scorer's ``regime_fit`` term is correspondingly discounted.
"""

from __future__ import annotations

from collections.abc import Sequence
from datetime import datetime

from imperalx.config import AppConfig
from imperalx.data.schemas import (
    Bar,
    EventRegime,
    MarketCondition,
    RegimeState,
    TrendState,
    VolatilityRegime,
    VolatilityState,
)
from imperalx.errors import InsufficientDataError
from imperalx.logging import get_logger
from imperalx.regime import features as feat
from imperalx.regime.base import RegimeClassifier

log = get_logger("regime.classifier")


class DeterministicRegimeClassifier(RegimeClassifier):
    """Rule-based, reproducible, fully auditable regime classification."""

    name = "deterministic"

    def __init__(self, config: AppConfig) -> None:
        self.config = config
        self.cfg = config.regime

    def min_bars_required(self) -> int:
        c = self.cfg
        return max(
            c.trend.slow_ma,
            c.market_condition.adx_lookback * 2 + 1,
            c.market_condition.efficiency_lookback + 1,
            20,
        )

    # ---- main entry -----------------------------------------------------

    def classify(
        self,
        symbol: str,
        asof: datetime,
        bars: Sequence[Bar],
        volatility: VolatilityState | None = None,
        event_regime: EventRegime = EventRegime.NORMAL,
    ) -> RegimeState:
        need = self.min_bars_required()
        if len(bars) < need:
            raise InsufficientDataError(
                "insufficient bars to classify regime", symbol=symbol, have=len(bars), need=need
            )

        features: dict[str, float] = {}
        rationale: list[str] = []

        trend, trend_conf = self._trend(bars, features, rationale)
        vol_regime, vol_conf = self._volatility(bars, volatility, features, rationale)
        condition, cond_conf = self._market_condition(bars, features, rationale)

        if event_regime is EventRegime.EVENT_ACTIVE:
            rationale.append("event window is active")

        confidence = round((trend_conf + vol_conf + cond_conf) / 3.0, 3)

        state = RegimeState(
            symbol=symbol.upper(),
            asof=asof,
            trend=trend,
            volatility=vol_regime,
            event=event_regime,
            market_condition=condition,
            confidence=confidence,
            features={k: round(v, 5) for k, v in features.items()},
            rationale=tuple(rationale),
        )
        log.debug("regime classified", symbol=symbol, label=state.label, confidence=confidence)
        return state

    # ---- dimensions -----------------------------------------------------

    def _trend(
        self, bars: Sequence[Bar], features: dict[str, float], rationale: list[str]
    ) -> tuple[TrendState, float]:
        cfg = self.cfg.trend
        spread_z = feat.ma_spread_z(bars, cfg.fast_ma, cfg.slow_ma)
        slope = feat.price_slope(bars, cfg.slope_lookback)
        features["ma_spread_atr"] = spread_z
        features["log_price_slope_annualized"] = slope

        band = cfg.neutral_band
        if abs(spread_z) < band:
            rationale.append(
                f"MA spread {spread_z:+.2f} ATR is inside the neutral band (±{band}) → neutral"
            )
            return TrendState.NEUTRAL, round(0.45 + 0.35 * (1 - abs(spread_z) / band), 3)

        ma_direction = TrendState.BULLISH if spread_z > 0 else TrendState.BEARISH
        slope_direction = TrendState.BULLISH if slope > 0 else TrendState.BEARISH

        if ma_direction is not slope_direction:
            rationale.append(
                f"MA spread ({spread_z:+.2f} ATR) and price slope ({slope:+.1%}/yr) disagree → neutral"
            )
            return TrendState.NEUTRAL, 0.35

        strength = min(1.0, abs(spread_z) / (band * 4.0))
        rationale.append(
            f"MA spread {spread_z:+.2f} ATR and slope {slope:+.1%}/yr agree → {ma_direction.value}"
        )
        return ma_direction, round(0.55 + 0.40 * strength, 3)

    def _volatility(
        self,
        bars: Sequence[Bar],
        volatility: VolatilityState | None,
        features: dict[str, float],
        rationale: list[str],
    ) -> tuple[VolatilityRegime, float]:
        cfg = self.cfg.volatility
        rv_cfg = self.config.volatility.realized
        lookback = rv_cfg.primary_lookback

        current = volatility.realized_volatility if volatility else None
        if current is None:
            try:
                from imperalx.volatility.realized import close_to_close

                current = close_to_close(bars, lookback, rv_cfg.annualization_factor)
            except InsufficientDataError:
                rationale.append("volatility regime unavailable → assumed normal, confidence low")
                return VolatilityRegime.NORMAL, 0.2

        features["realized_volatility"] = current

        history_len = min(cfg.lookback_days, max(30, len(bars) - lookback - 1))
        try:
            history = feat.rolling_realized_vol(bars, lookback, history_len)
        except InsufficientDataError:
            rationale.append(
                f"no vol history for a percentile; using absolute fallback on {current:.1%}"
            )
            regime = (
                VolatilityRegime.LOW
                if current < 0.15
                else VolatilityRegime.HIGH
                if current > 0.35
                else VolatilityRegime.NORMAL
            )
            return regime, 0.30

        pct = feat.volatility_percentile(current, history)
        if pct is None:
            rationale.append("vol history too short for a percentile → normal, confidence low")
            return VolatilityRegime.NORMAL, 0.25

        features["realized_vol_percentile"] = pct
        if pct <= cfg.low_percentile:
            regime, distance = (
                VolatilityRegime.LOW,
                (cfg.low_percentile - pct) / max(cfg.low_percentile, 1e-6),
            )
        elif pct >= cfg.high_percentile:
            regime, distance = (
                VolatilityRegime.HIGH,
                (pct - cfg.high_percentile) / max(1 - cfg.high_percentile, 1e-6),
            )
        else:
            regime = VolatilityRegime.NORMAL
            midpoint = (cfg.low_percentile + cfg.high_percentile) / 2
            half_width = (cfg.high_percentile - cfg.low_percentile) / 2
            distance = 1.0 - abs(pct - midpoint) / max(half_width, 1e-6)

        rationale.append(
            f"realized vol {current:.1%} sits at the {pct:.0%} percentile of its "
            f"{len(history)}-day history → {regime.value}"
        )
        return regime, round(0.55 + 0.40 * min(1.0, max(0.0, distance)), 3)

    def _market_condition(
        self, bars: Sequence[Bar], features: dict[str, float], rationale: list[str]
    ) -> tuple[MarketCondition, float]:
        cfg = self.cfg.market_condition
        adx_value = feat.adx(bars, cfg.adx_lookback)
        er = feat.efficiency_ratio(bars, cfg.efficiency_lookback)
        features["adx"] = adx_value
        features["efficiency_ratio"] = er

        trending_by_adx = adx_value >= cfg.trending_threshold
        ranging_by_adx = adx_value <= cfg.range_threshold
        trending_by_er = er >= 0.35
        ranging_by_er = er <= 0.20

        if trending_by_adx and trending_by_er:
            rationale.append(f"ADX {adx_value:.1f} and efficiency {er:.2f} both indicate a trend")
            return MarketCondition.TRENDING, round(min(0.95, 0.60 + er), 3)
        if ranging_by_adx and ranging_by_er:
            rationale.append(f"ADX {adx_value:.1f} and efficiency {er:.2f} both indicate a range")
            return MarketCondition.RANGE_BOUND, round(min(0.95, 0.60 + (0.20 - er) * 2), 3)

        rationale.append(f"ADX {adx_value:.1f} and efficiency {er:.2f} do not agree → transitional")
        return MarketCondition.TRANSITIONAL, 0.45


def build_classifier(config: AppConfig) -> RegimeClassifier:
    """Factory keyed off ``regime.classifier``."""
    kind = config.regime.classifier
    if kind == "deterministic":
        return DeterministicRegimeClassifier(config)
    raise InsufficientDataError(f"unknown regime classifier '{kind}'", supported=["deterministic"])


__all__ = ["DeterministicRegimeClassifier", "build_classifier"]
