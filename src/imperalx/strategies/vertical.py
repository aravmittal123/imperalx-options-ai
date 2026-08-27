"""Shared machinery for debit vertical spreads.

A bull call spread and a bear put spread are the same structure reflected: buy
the nearer-the-money option, sell the further one, same expiration.  Rather than
duplicate ~150 lines with the inequalities flipped — where a sign error would
hide for a long time — the mechanics live here once and the two public plugins
supply only what genuinely differs: which right they trade, which direction the
short strike sits, and which trend regime they belong to.

**Why a vertical rather than a naked long option.** Selling the further strike
pays for part of the near one, which cuts the debit, cuts theta, and cuts vega.
The cost is a capped profit. In practice this is the trade-off that makes
directional options positions survivable: a long call is a bet on direction
*and* on volatility not falling, while a spread is much closer to a pure
directional bet.

**Failure modes this file guards against.**

* *Paying too much for the width.* A spread whose debit is most of its width has
  almost no reward left. Guarded by ``min_reward_to_risk``.
* *Illiquid short strikes.* The short leg is the one that becomes hard to close.
  Structure liquidity is scored as the worst leg (see
  :mod:`imperalx.options.liquidity`), so a bad short leg cannot be averaged away.
* *A directional bet with no directional evidence.* The regime filter in
  ``configs/strategies.yaml`` restricts each spread to its own trend regime, and
  the drift used in the edge model is deliberately modest.
"""

from __future__ import annotations

from abc import abstractmethod

from imperalx.data.schemas import MarketState, OptionContract, OptionRight, OrderSide, TrendState
from imperalx.options import liquidity as liq
from imperalx.options.chain import ChainAnalyzer, ChainView
from imperalx.strategies.base import Strategy, StrategyContext
from imperalx.strategies.edge import (
    estimate_edge,
    forecast_volatility,
    regime_drift,
    transaction_cost_ratio,
)
from imperalx.strategies.models import StrategyCandidate, build_candidate


class DebitVerticalSpread(Strategy):
    """Base for ``bull_call_spread`` and ``bear_put_spread``."""

    #: Which option right the structure is built from.
    right: OptionRight = OptionRight.CALL
    #: ``+1`` when the short strike sits above the long strike (bull call),
    #: ``-1`` when it sits below (bear put).
    short_strike_sign: int = 1
    #: The trend regime this spread expresses.
    trend: TrendState = TrendState.BULLISH

    # ---- applicability ---------------------------------------------------

    def supports(self, market_state: MarketState) -> bool:
        if not market_state.has_chain:
            return False
        if not self.regime_allows(market_state):
            return False
        if market_state.volatility.realized_volatility is None:
            self.log.debug("no realized vol; cannot forecast", symbol=market_state.symbol)
            return False
        return True

    # ---- generation -------------------------------------------------------

    def generate_candidates(self, context: StrategyContext) -> list[StrategyCandidate]:
        view = context.chain_view
        ms = context.market_state
        spot = context.spot

        long_delta = float(context.param("long_delta", 0.55))
        width_pct = float(context.param("width_pct_of_spot", 0.05))
        min_rr = float(context.param("min_reward_to_risk", 1.20))

        forecast = forecast_volatility(
            ms.volatility.realized_volatility, ms.volatility.implied_volatility
        )
        if forecast is None or view.dte <= 0:
            return []
        drift = regime_drift(self.trend, forecast)

        analyzer = ChainAnalyzer(self.config)
        long_contract = analyzer.contract_at_delta(
            view,
            long_delta,
            self.right,
            fallback_moneyness=0.0,
            implied_vol=ms.volatility.implied_volatility,
        )
        if long_contract is None or not long_contract.is_quoted:
            return []

        candidates: list[StrategyCandidate] = []
        # Ladder of widths: the "right" width is an empirical question, so
        # generate several and let the scorer compare them on equal terms.
        for width_multiple in (0.6, 1.0, 1.4, 1.8):
            width = width_pct * width_multiple * spot
            short_contract = self._short_leg(view, long_contract, width)
            if short_contract is None:
                continue

            candidate = self._build(
                context, view, long_contract, short_contract, forecast, drift, min_rr
            )
            if candidate is not None:
                candidates.append(candidate)

        cap = self.config.strategies_runtime.max_candidates_per_strategy
        candidates.sort(key=lambda c: -c.expected_edge)
        return candidates[:cap]

    def _short_leg(
        self, view: ChainView, long_contract: OptionContract, width: float
    ) -> OptionContract | None:
        target = long_contract.strike + self.short_strike_sign * width
        pool = view.calls if self.right is OptionRight.CALL else view.puts
        eligible = [
            c
            for c in pool
            if c.is_quoted
            and (
                c.strike > long_contract.strike
                if self.short_strike_sign > 0
                else c.strike < long_contract.strike
            )
        ]
        if not eligible:
            return None
        return min(eligible, key=lambda c: abs(c.strike - target))

    def _build(
        self,
        context: StrategyContext,
        view: ChainView,
        long_contract: OptionContract,
        short_contract: OptionContract,
        forecast: float,
        drift: float,
        min_reward_to_risk: float,
    ) -> StrategyCandidate | None:
        ms = context.market_state
        spot = context.spot

        structure_liq = liq.score_structure(
            [long_contract, short_contract], self.config.options.liquidity
        )
        long_leg = self.build_leg(long_contract, OrderSide.BUY, 1, structure_liq.score)
        short_leg = self.build_leg(short_contract, OrderSide.SELL, 1, structure_liq.score)
        legs = [long_leg, short_leg]

        fees = self.fees_for_structure(len(legs))
        debit = long_leg.entry_price - short_leg.entry_price
        if debit <= 0:
            # A "debit" spread that prices as a credit means the quotes are
            # crossed or stale. Refuse it rather than book a free lunch.
            self.log.debug(
                "vertical priced as a credit; refusing",
                long=long_contract.symbol,
                short=short_contract.symbol,
                debit=round(debit, 4),
            )
            return None

        width = abs(short_contract.strike - long_contract.strike)
        multiplier = self.config.strategies_runtime.contract_multiplier
        theoretical_max_profit = (width - debit) * multiplier
        theoretical_max_loss = debit * multiplier
        if theoretical_max_loss <= 0:
            return None
        reward_to_risk = theoretical_max_profit / theoretical_max_loss
        if reward_to_risk < min_reward_to_risk:
            self.log.debug(
                "vertical reward/risk below minimum",
                rr=round(reward_to_risk, 3),
                min=min_reward_to_risk,
                width=width,
            )
            return None

        edge = estimate_edge(
            legs, spot, forecast, view.dte, drift=drift, fees=fees, multiplier=multiplier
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
            liquidity_score=structure_liq.score,
            regime_fit_score=self.regime_fit(ms),
            transaction_cost_score=1.0 - transaction_cost_ratio(legs, fees),
            thesis=self.spec.thesis,
            metadata={
                "long_strike": long_contract.strike,
                "short_strike": short_contract.strike,
                "width": round(width, 4),
                "width_pct_of_spot": round(width / spot, 5) if spot > 0 else 0.0,
                "debit": round(debit, 4),
                "debit_to_width": round(debit / width, 4) if width > 0 else 1.0,
                "reward_to_risk": round(reward_to_risk, 4),
                "long_delta": long_contract.greeks.delta,
                "short_delta": short_contract.greeks.delta,
                "probability_of_profit": round(edge.probability_of_profit, 4),
                "assumed_drift": round(drift, 5),
                "forecast_vol": round(forecast, 4),
            },
        )

        target = candidate.break_evens[0] if candidate.break_evens else spot
        move = (target - spot) / spot if spot > 0 else 0.0
        return candidate.model_copy(
            update={
                "rationale": (
                    f"{self.trend.value} view: long {long_contract.strike:g} / "
                    f"short {short_contract.strike:g} ({width:g} wide)",
                    f"debit {debit:.2f} for a {width:g} width — "
                    f"{reward_to_risk:.2f}:1 reward to risk",
                    f"break-even {target:.2f} needs a {move:+.1%} move; "
                    f"model P(profit) {edge.probability_of_profit:.0%}",
                    f"drift assumption {drift:+.1%}/yr from the {self.trend.value} regime",
                ),
                "warnings": (
                    ("debit is more than 60% of the width — little reward left",)
                    if debit / width > 0.60
                    else ()
                ),
            }
        )

    # ---- characterisation -------------------------------------------------

    def estimate_payoff(self, candidate: StrategyCandidate) -> dict[str, float]:
        meta = candidate.metadata
        return {
            "debit": float(meta.get("debit", candidate.net_debit)),
            "width": float(meta.get("width", 0.0)),
            "max_profit": candidate.max_profit if candidate.max_profit != float("inf") else 0.0,
            "max_loss": candidate.max_loss,
            "break_even": candidate.break_evens[0] if candidate.break_evens else 0.0,
            "reward_to_risk": float(meta.get("reward_to_risk", 0.0)),
            "probability_of_profit": float(meta.get("probability_of_profit", 0.0)),
        }

    def estimate_risk(self, candidate: StrategyCandidate) -> dict[str, float]:
        return {
            "max_loss": candidate.max_loss,
            "max_loss_is_debit_paid": 1.0,
            "net_delta": candidate.net_delta or 0.0,
            "net_vega": candidate.net_vega or 0.0,
            "assignment_risk_on_short_leg": 1.0,
            "debit_to_width": float(candidate.metadata.get("debit_to_width", 1.0)),
            "days_to_expiration": float(candidate.days_to_expiration),
        }

    def score(self, candidate: StrategyCandidate, market_state: MarketState) -> float:
        return candidate.expected_edge

    @abstractmethod
    def name(self) -> str: ...


__all__ = ["DebitVerticalSpread"]
