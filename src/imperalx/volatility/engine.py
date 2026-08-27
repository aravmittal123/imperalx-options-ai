"""Assembles a :class:`~imperalx.data.schemas.VolatilityState`.

One entry point, :meth:`VolatilityEngine.analyze`, which the Volatility Agent
calls.  Everything it produces is computed from bars and quotes; nothing here
consults an LLM, and nothing downstream may overwrite these fields.

Degradation policy: any individual reading may come back ``None`` — no chain, a
lookback with too little history, an IV solve that will not converge.  Each miss
is appended to ``VolatilityState.notes`` so the audit log shows exactly which
inputs a decision did and did not have.  A ``None`` never becomes a zero.
"""

from __future__ import annotations

from collections.abc import Sequence
from datetime import date, datetime

from imperalx.config import AppConfig
from imperalx.data.schemas import Bar, OptionChain, VolatilityState
from imperalx.errors import CalculationError, InsufficientDataError
from imperalx.logging import get_logger
from imperalx.volatility import expected_move as em
from imperalx.volatility import implied as iv_mod
from imperalx.volatility import realized as rv_mod
from imperalx.volatility import skew as skew_mod
from imperalx.volatility import term_structure as ts_mod

log = get_logger("volatility.engine")


class VolatilityEngine:
    """Deterministic volatility analysis for one symbol at one point in time."""

    def __init__(self, config: AppConfig) -> None:
        self.config = config
        self.cfg = config.volatility

    def analyze(
        self,
        symbol: str,
        asof: datetime,
        bars: Sequence[Bar],
        chain: OptionChain | None = None,
        target_expiration: date | None = None,
        iv_history: Sequence[float] | None = None,
    ) -> VolatilityState:
        notes: list[str] = []
        asof_date = asof.date()

        realized, by_lookback = self._realized(bars, notes)
        expiration = self._choose_expiration(chain, asof_date, target_expiration, notes)
        implied, iv_curve = self._implied(chain, expiration, asof_date, notes)
        move_pct, move_method = self._expected_move(chain, expiration, implied, asof_date, notes)
        slope, term_state = self._term_structure(iv_curve, asof_date, notes)
        skew_value, skew_state = self._skew(chain, expiration, asof_date, notes)

        spot = chain.underlying_price if chain else (bars[-1].close if bars else None)
        move_abs = move_pct * spot if (move_pct is not None and spot) else None

        rank = iv_mod.iv_rank(implied, list(iv_history)) if (implied and iv_history) else None

        return VolatilityState(
            symbol=symbol.upper(),
            asof=asof,
            realized_volatility=realized,
            realized_by_lookback=by_lookback,
            realized_estimator=self.cfg.realized.estimator,
            implied_volatility=implied,
            iv_by_expiration={d.isoformat(): round(v, 6) for d, v in iv_curve.items()},
            expected_move_pct=move_pct,
            expected_move_abs=move_abs,
            expected_move_method=move_method,
            term_structure_slope=slope,
            term_structure_state=term_state,
            skew_25d=skew_value,
            skew_state=skew_state,
            iv_rank=rank,
            notes=tuple(notes),
        )

    # ---- components -----------------------------------------------------

    def _realized(
        self, bars: Sequence[Bar], notes: list[str]
    ) -> tuple[float | None, dict[int, float]]:
        cfg = self.cfg.realized
        by_lookback = rv_mod.realized_term_structure(
            bars, cfg.lookbacks, cfg.estimator, cfg.annualization_factor
        )
        primary = by_lookback.get(cfg.primary_lookback)
        if primary is None:
            try:
                primary = rv_mod.realized_volatility(
                    bars, cfg.primary_lookback, cfg.estimator, cfg.annualization_factor
                )
            except (InsufficientDataError, CalculationError) as exc:
                notes.append(f"realized_vol unavailable: {exc.message}")
                log.debug("realized vol unavailable", error=str(exc))
                return None, by_lookback
        return primary, by_lookback

    def _choose_expiration(
        self,
        chain: OptionChain | None,
        asof: date,
        target: date | None,
        notes: list[str],
    ) -> date | None:
        if chain is None or chain.is_empty():
            notes.append("no option chain supplied; IV-derived readings unavailable")
            return None
        if target is not None and target in chain.expirations:
            return target
        prefer = self.config.options.expirations.prefer_dte
        eligible = [e for e in chain.expirations if e > asof]
        if not eligible:
            notes.append("chain has no expiration after asof")
            return None
        return min(eligible, key=lambda e: abs((e - asof).days - prefer))

    def _implied(
        self,
        chain: OptionChain | None,
        expiration: date | None,
        asof: date,
        notes: list[str],
    ) -> tuple[float | None, dict[date, float]]:
        if chain is None or expiration is None:
            return None, {}
        curve = iv_mod.iv_by_expiration(chain, self.cfg.implied, asof)
        atm = curve.get(expiration)
        if atm is None:
            atm = iv_mod.atm_implied_volatility(chain, expiration, self.cfg.implied, asof)
        if atm is None:
            notes.append(f"no usable ATM IV for {expiration.isoformat()}")
        return atm, curve

    def _expected_move(
        self,
        chain: OptionChain | None,
        expiration: date | None,
        implied: float | None,
        asof: date,
        notes: list[str],
    ) -> tuple[float | None, str]:
        if expiration is None:
            return None, "unavailable"
        dte = (expiration - asof).days
        try:
            value, method = em.compute(chain, expiration, implied, dte, self.cfg.expected_move)
        except CalculationError as exc:
            notes.append(f"expected_move failed: {exc.message}")
            return None, "unavailable"
        if value is None:
            notes.append("expected_move unavailable (no straddle price and no IV)")
        elif method.endswith("_fallback"):
            notes.append(f"expected_move used fallback method: {method}")
        return value, method

    def _term_structure(
        self, iv_curve: dict[date, float], asof: date, notes: list[str]
    ) -> tuple[float | None, str]:
        cfg = self.cfg.term_structure
        slope = ts_mod.slope(iv_curve, asof, cfg)
        state = ts_mod.classify(slope, cfg)
        if state == "unknown":
            notes.append("term structure unavailable (need both a near and a far expiration)")
        return slope, state

    def _skew(
        self, chain: OptionChain | None, expiration: date | None, asof: date, notes: list[str]
    ) -> tuple[float | None, str]:
        if chain is None or expiration is None:
            return None, "unknown"
        reading = skew_mod.measure(chain, expiration, self.cfg.skew, self.cfg.implied, asof)
        if reading.state == "unknown":
            notes.append("skew unavailable")
        elif reading.method == "strike_band":
            notes.append("skew measured from fixed strike band (chain had no deltas)")
        return reading.value, reading.state

    # ---- convenience ----------------------------------------------------

    def iv_rv_assessment(self, state: VolatilityState) -> str:
        """Plain-language read on premium richness — used in explanations only.

        Deliberately returns a label, never a number the scorer could consume:
        the scorer reads ``iv_rv_ratio`` directly.
        """
        ratio = state.iv_rv_ratio
        if ratio is None:
            return "unknown"
        if ratio >= 1.35:
            return "implied volatility is rich relative to realized"
        if ratio >= 1.10:
            return "implied volatility is modestly above realized"
        if ratio >= 0.90:
            return "implied and realized volatility are broadly in line"
        return "implied volatility is cheap relative to realized"


__all__ = ["VolatilityEngine"]
