"""Long strangle — buy an out-of-the-money call and an out-of-the-money put.

**Thesis.** The same volatility thesis as the straddle, expressed more cheaply.

**The trade-off, stated precisely.** A strangle costs less, so the loss if
nothing happens is smaller, and the percentage return on a large move is
larger.  In exchange the break-evens are further out, so it needs a *bigger*
move to make anything at all.  Which of the two is better is not a matter of
taste — it depends on the shape of the forecast distribution, and this plugin
answers it numerically rather than by preference:
:func:`~imperalx.strategies.edge.estimate_edge` integrates each structure's
payoff against the same forecast, so the straddle and the strangle land in the
same ranking on the same basis.  ``docs/strategy_research.md`` records what that
comparison typically shows.

**Skew matters here and does not for a straddle.** A 30-delta put and a
30-delta call are not equidistant from spot in an equity name — the put skew
pushes the put strike closer.  The plugin therefore resolves both wings from
*actual chain deltas* where available, prices each at its own skewed IV, and
never assumes symmetry.

**Failure modes.** All the straddle's, amplified: theta bleed relative to
premium is worse, and the required move is larger.  Guarded by
``max_iv_rv_ratio``, ``max_debit_pct_of_spot``, and the shared edge model.
"""

from __future__ import annotations

from imperalx.data.schemas import MarketState, OptionRight, OrderSide
from imperalx.logging import get_logger
from imperalx.options import liquidity as liq
from imperalx.options.chain import ChainAnalyzer
from imperalx.strategies.base import Strategy, StrategyContext
from imperalx.strategies.edge import (
    estimate_edge,
    forecast_volatility,
    transaction_cost_ratio,
)
from imperalx.strategies.models import StrategyCandidate, build_candidate
from imperalx.volatility.expected_move import expected_absolute_move

log = get_logger("strategies.strangle")


class LongStrangle(Strategy):
    """Buy an OTM call and an OTM put at the same expiration."""

    key = "long_strangle"
    direction = "volatility_long"

    def name(self) -> str:
        return self.key

    def supports(self, market_state: MarketState) -> bool:
        if not market_state.has_chain or not self.regime_allows(market_state):
            return False
        if market_state.volatility.realized_volatility is None:
            return False
        ratio = market_state.volatility.iv_rv_ratio
        max_ratio = float(self.spec.params.get("max_iv_rv_ratio", 1.45))
        if ratio is not None and ratio > max_ratio:
            self.log.debug(
                "premium too rich for a long strangle",
                symbol=market_state.symbol,
                iv_rv=round(ratio, 3),
                max=max_ratio,
            )
            return False
        return True

    def generate_candidates(self, context: StrategyContext) -> list[StrategyCandidate]:
        view = context.chain_view
        ms = context.market_state
        spot = context.spot

        base_delta = float(context.param("wing_delta", 0.30))
        fallback = float(context.param("fallback_wing_moneyness", 0.05))
        max_debit_pct = float(context.param("max_debit_pct_of_spot", 0.06))

        forecast = forecast_volatility(
            ms.volatility.realized_volatility, ms.volatility.implied_volatility
        )
        if forecast is None or view.dte <= 0:
            return []

        analyzer = ChainAnalyzer(self.config)
        implied = ms.volatility.implied_volatility
        forecast_move = expected_absolute_move(forecast, view.dte)

        # Try several wing widths: the delta a strangle "should" use is an
        # empirical question, so generate a small ladder and let scoring decide.
        deltas = sorted({round(base_delta + d, 3) for d in (-0.10, -0.05, 0.0, 0.05)} - {0.0})
        deltas = [d for d in deltas if 0.05 < d < 0.50]

        candidates: list[StrategyCandidate] = []
        seen: set[tuple[float, float]] = set()

        for delta in deltas:
            call = analyzer.contract_at_delta(view, delta, OptionRight.CALL, fallback, implied)
            put = analyzer.contract_at_delta(view, delta, OptionRight.PUT, fallback, implied)
            if call is None or put is None or not call.is_quoted or not put.is_quoted:
                continue
            if call.strike <= spot <= put.strike:
                continue  # inverted; not a strangle
            pair = (call.strike, put.strike)
            if pair in seen:
                continue
            seen.add(pair)

            structure_liq = liq.score_structure([call, put], self.config.options.liquidity)
            call_leg = self.build_leg(call, OrderSide.BUY, 1, structure_liq.score)
            put_leg = self.build_leg(put, OrderSide.BUY, 1, structure_liq.score)
            legs = [call_leg, put_leg]

            fees = self.fees_for_structure(len(legs))
            debit = call_leg.entry_price + put_leg.entry_price
            debit_pct = debit / spot if spot > 0 else 1.0
            if debit_pct > max_debit_pct:
                continue

            edge = estimate_edge(
                legs,
                spot,
                forecast,
                view.dte,
                drift=0.0,
                fees=fees,
                multiplier=self.config.strategies_runtime.contract_multiplier,
            )

            candidate = build_candidate(
                strategy=self.key,
                symbol=ms.symbol,
                asof=ms.asof,
                expiration=view.expiration,
                direction=self.direction,
                legs=legs,
                spot=spot,
                regime=ms.regime,
                fees=fees,
                implied_volatility=implied,
                realized_volatility=ms.volatility.realized_volatility,
                expected_move_pct=ms.volatility.expected_move_pct,
                expected_edge=edge.expected_edge,
                liquidity_score=structure_liq.score,
                regime_fit_score=self.regime_fit(ms),
                transaction_cost_score=1.0 - transaction_cost_ratio(legs, fees),
                thesis=self.spec.thesis,
                metadata={
                    "target_delta": delta,
                    "call_strike": call.strike,
                    "put_strike": put.strike,
                    "call_delta": call.greeks.delta,
                    "put_delta": put.greeks.delta,
                    "wing_asymmetry_pct": round(
                        ((call.strike - spot) - (spot - put.strike)) / spot, 5
                    )
                    if spot > 0
                    else 0.0,
                    "debit_pct_of_spot": round(debit_pct, 5),
                    "probability_of_profit": round(edge.probability_of_profit, 4),
                    "forecast_vol": round(forecast, 4),
                },
            )

            move_needed = candidate.required_move_pct or 0.0
            warnings: list[str] = []
            if move_needed > forecast_move:
                warnings.append(
                    f"break-even needs {move_needed:.1%} but the forecast mean move is {forecast_move:.1%}"
                )
            asym = candidate.metadata["wing_asymmetry_pct"]
            rationale = [
                f"{delta:.0%}-delta wings: call {call.strike:g} / put {put.strike:g}",
                f"needs a {move_needed:.1%} move; forecast mean absolute move {forecast_move:.1%}",
                f"debit {debit:.2f} ({debit_pct:.1%} of spot), model P(profit) {edge.probability_of_profit:.0%}",
            ]
            if abs(asym) > 0.01:
                rationale.append(
                    f"wings are asymmetric by {asym:+.1%} of spot — skew, not a pricing error"
                )
            candidates.append(
                candidate.model_copy(
                    update={"rationale": tuple(rationale), "warnings": tuple(warnings)}
                )
            )

        cap = self.config.strategies_runtime.max_candidates_per_strategy
        candidates.sort(key=lambda c: -c.expected_edge)
        return candidates[:cap]

    def estimate_payoff(self, candidate: StrategyCandidate) -> dict[str, float]:
        spot = candidate.underlying_price
        lower = min(candidate.break_evens) if candidate.break_evens else spot
        upper = max(candidate.break_evens) if candidate.break_evens else spot
        return {
            "debit": candidate.net_debit,
            "lower_break_even": lower,
            "upper_break_even": upper,
            "dead_zone_width_pct": (upper - lower) / spot if spot > 0 else 0.0,
            "required_move_pct": candidate.required_move_pct or 0.0,
            "probability_of_profit": float(candidate.metadata.get("probability_of_profit", 0.0)),
        }

    def estimate_risk(self, candidate: StrategyCandidate) -> dict[str, float]:
        return {
            "max_loss": candidate.max_loss,
            "max_loss_is_full_debit": 1.0,
            "vega_exposure": candidate.net_vega or 0.0,
            "theta_per_day": sum((leg.theta or 0.0) * leg.signed_quantity for leg in candidate.legs)
            * 100,
            "wing_asymmetry_pct": float(candidate.metadata.get("wing_asymmetry_pct", 0.0)),
            "days_to_expiration": float(candidate.days_to_expiration),
        }

    def score(self, candidate: StrategyCandidate, market_state: MarketState) -> float:
        return candidate.expected_edge


__all__ = ["LongStrangle"]
