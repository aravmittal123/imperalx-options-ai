"""Long straddle — buy the ATM call and the ATM put.

**Thesis.** Realized movement between now and expiration exceeds the movement
the market is currently charging for.  Direction-agnostic: it profits from
magnitude.

**When it works.** Volatility is priced cheaply relative to what the underlying
actually does, and something is likely to move it.  The classic setup is a
low-IV, low-realized regime that is about to stop being quiet.

**When it fails, and why this plugin refuses those setups.**

* *Paying up into an event.*  IV rises into earnings and collapses the morning
  after.  A straddle bought at 1.6x realized can be right about the move and
  still lose to the crush.  Guarded by ``max_iv_rv_ratio``.
* *Theta.*  The position bleeds every day the move does not arrive.  The edge
  model accounts for this through the terminal distribution, but the plugin also
  refuses structures whose break-even distance exceeds the forecast move by more
  than ``min_expected_move_edge``.
* *Cost.*  An ATM straddle at 9% of spot needs a ~9% move to break even. Capped
  by ``max_debit_pct_of_spot``.

The straddle is the most expensive way to express a volatility view, which is
exactly why the strangle exists alongside it — see
:mod:`imperalx.strategies.strangle` and the comparison in
``docs/strategy_research.md``.
"""

from __future__ import annotations

from imperalx.data.schemas import MarketState, OrderSide
from imperalx.logging import get_logger
from imperalx.strategies.base import Strategy, StrategyContext
from imperalx.strategies.edge import (
    estimate_edge,
    forecast_volatility,
    transaction_cost_ratio,
)
from imperalx.strategies.models import StrategyCandidate, build_candidate

log = get_logger("strategies.straddle")


def _forecast_absolute_move(forecast_vol: float, dte: int) -> float:
    """Mean absolute move under the forecast — the honest hurdle for long premium.

    ``E|move| = sigma * sqrt(T) * sqrt(2/pi)``, which is ~0.8x the 1-sigma move.
    Comparing a break-even against the 1-sigma move instead would make every
    long-premium structure look better than it is.
    """
    from imperalx.volatility.expected_move import expected_absolute_move

    return expected_absolute_move(forecast_vol, dte)


class LongStraddle(Strategy):
    """Buy the at-the-money call and put at the same strike and expiration."""

    key = "long_straddle"
    direction = "volatility_long"

    def name(self) -> str:
        return self.key

    # ---- applicability ---------------------------------------------------

    def supports(self, market_state: MarketState) -> bool:
        if not market_state.has_chain:
            return False
        if not self.regime_allows(market_state):
            return False

        vol = market_state.volatility
        if vol.realized_volatility is None:
            self.log.debug("no realized vol; straddle needs a forecast", symbol=market_state.symbol)
            return False

        ratio = vol.iv_rv_ratio
        max_ratio = float(self.spec.params.get("max_iv_rv_ratio", 1.35))
        if ratio is not None and ratio > max_ratio:
            self.log.debug(
                "premium too rich for a long straddle",
                symbol=market_state.symbol,
                iv_rv=round(ratio, 3),
                max=max_ratio,
            )
            return False
        return True

    # ---- candidate generation --------------------------------------------

    def generate_candidates(self, context: StrategyContext) -> list[StrategyCandidate]:
        view = context.chain_view
        ms = context.market_state
        spot = context.spot

        max_debit_pct = float(context.param("max_debit_pct_of_spot", 0.09))
        min_edge = float(context.param("min_expected_move_edge", 0.05))

        forecast = forecast_volatility(
            ms.volatility.realized_volatility, ms.volatility.implied_volatility
        )
        if forecast is None or view.dte <= 0:
            return []
        drift = 0.0  # a straddle is direction-agnostic by construction

        candidates: list[StrategyCandidate] = []
        # Consider the nearest strikes to spot rather than only the single
        # closest: on a wide strike grid the "second best" ATM strike is often
        # cheaper and better quoted.
        ladder = self._atm_strikes(context, count=3)

        for strike in ladder:
            call = view.call_at(strike)
            put = view.put_at(strike)
            if call is None or put is None or not call.is_quoted or not put.is_quoted:
                continue

            from imperalx.options import liquidity as liq

            leg_liquidity = liq.score_structure([call, put], self.config.options.liquidity)
            call_leg = self.build_leg(call, OrderSide.BUY, 1, leg_liquidity.score)
            put_leg = self.build_leg(put, OrderSide.BUY, 1, leg_liquidity.score)
            legs = [call_leg, put_leg]

            fees = self.fees_for_structure(len(legs))
            debit = call_leg.entry_price + put_leg.entry_price
            debit_pct = debit / spot if spot > 0 else 1.0
            warnings: list[str] = []

            if debit_pct > max_debit_pct:
                self.log.debug(
                    "straddle too expensive",
                    strike=strike,
                    debit_pct=round(debit_pct, 4),
                    max=max_debit_pct,
                )
                continue

            edge = estimate_edge(
                legs,
                spot,
                forecast,
                view.dte,
                drift=drift,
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
                implied_volatility=ms.volatility.implied_volatility,
                realized_volatility=ms.volatility.realized_volatility,
                expected_move_pct=ms.volatility.expected_move_pct,
                expected_edge=edge.expected_edge,
                liquidity_score=leg_liquidity.score,
                regime_fit_score=self.regime_fit(ms),
                transaction_cost_score=1.0 - transaction_cost_ratio(legs, fees),
                thesis=self.spec.thesis,
                metadata={
                    "atm_strike": strike,
                    "debit_pct_of_spot": round(debit_pct, 5),
                    "probability_of_profit": round(edge.probability_of_profit, 4),
                    "forecast_vol": round(forecast, 4),
                    "iv_rv_ratio": round(ms.volatility.iv_rv_ratio, 4)
                    if ms.volatility.iv_rv_ratio
                    else None,
                    "liquidity_notes": list(leg_liquidity.notes[:4]),
                },
            )

            move_needed = candidate.required_move_pct
            forecast_move = _forecast_absolute_move(forecast, view.dte)
            rationale: list[str] = [
                f"forecast volatility {forecast:.1%} vs implied "
                f"{(ms.volatility.implied_volatility or 0):.1%}",
                f"model probability of profit {edge.probability_of_profit:.0%}",
            ]

            if move_needed is not None:
                headroom = forecast_move - move_needed
                rationale.insert(
                    0,
                    f"needs a {move_needed:.1%} move to break even; the forecast "
                    f"mean absolute move is {forecast_move:.1%} "
                    f"({'favourable' if headroom > 0 else 'unfavourable'} by {abs(headroom):.1%})",
                )
                # `min_expected_move_edge` is a hard hurdle: the forecast move must
                # clear the break-even by this margin, or the structure is only
                # profitable on a tail outcome.
                if headroom < -min_edge:
                    self.log.debug(
                        "straddle break-even too far beyond the forecast move",
                        strike=strike,
                        needed=round(move_needed, 4),
                        forecast=round(forecast_move, 4),
                        min_edge=min_edge,
                    )
                    continue
                if headroom < 0:
                    warnings.append(f"break-even is {abs(headroom):.1%} beyond the forecast move")

            candidates.append(
                candidate.model_copy(
                    update={"rationale": tuple(rationale), "warnings": tuple(warnings)}
                )
            )

        cap = self.config.strategies_runtime.max_candidates_per_strategy
        candidates.sort(key=lambda c: -c.expected_edge)
        return candidates[:cap]

    def _atm_strikes(self, context: StrategyContext, count: int) -> list[float]:
        spot = context.spot
        strikes = context.chain_view.strikes
        if not strikes:
            return []
        return sorted(strikes, key=lambda k: abs(k - spot))[:count]

    # ---- characterisation -------------------------------------------------

    def estimate_payoff(self, candidate: StrategyCandidate) -> dict[str, float]:
        spot = candidate.underlying_price
        lower = min(candidate.break_evens) if candidate.break_evens else spot
        upper = max(candidate.break_evens) if candidate.break_evens else spot
        return {
            "debit": candidate.net_debit,
            "lower_break_even": lower,
            "upper_break_even": upper,
            "break_even_width_pct": (upper - lower) / spot if spot > 0 else 0.0,
            "required_move_pct": candidate.required_move_pct or 0.0,
            "max_profit_is_unbounded": 1.0,
            "probability_of_profit": float(candidate.metadata.get("probability_of_profit", 0.0)),
        }

    def estimate_risk(self, candidate: StrategyCandidate) -> dict[str, float]:
        """Advisory risks. The risk engine re-derives everything it gates on."""
        iv_rv = candidate.metadata.get("iv_rv_ratio")
        return {
            "max_loss": candidate.max_loss,
            "max_loss_pct_of_notional": candidate.max_loss / (candidate.underlying_price * 100),
            "vega_exposure": candidate.net_vega or 0.0,
            "theta_per_day": sum((leg.theta or 0.0) * leg.signed_quantity for leg in candidate.legs)
            * 100,
            "iv_crush_exposure": float(iv_rv) if iv_rv else 0.0,
            "days_to_expiration": float(candidate.days_to_expiration),
        }

    def score(self, candidate: StrategyCandidate, market_state: MarketState) -> float:
        return candidate.expected_edge


__all__ = ["LongStraddle"]
