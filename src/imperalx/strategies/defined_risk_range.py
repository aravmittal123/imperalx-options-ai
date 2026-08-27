"""Defined-risk range structure — an iron condor.

**Thesis.** Implied volatility is rich relative to realized, the market is
range-bound, and premium sold inside the expected range is being overpaid for.

**The structure.** Four legs, one expiration:

    long  put   (lower wing)      <- caps downside loss
    short put   (lower short)     <- collects premium
    short call  (upper short)     <- collects premium
    long  call   (upper wing)     <- caps upside loss

Maximum loss is ``width − credit`` per side, and it is *structural*: the long
wings are bought at entry, in the same order, not "managed" later.

**Why the wings are non-negotiable.**  The spec is explicit — no uncontrolled
naked option selling (§15) — and the architecture enforces it in three
independent places rather than by convention:

1. this plugin always builds four legs and refuses to emit a candidate if a
   wing cannot be filled;
2. :func:`~imperalx.strategies.models.analyze_payoff` derives
   ``is_defined_risk`` from the payoff curve's tail slope, so an unhedged short
   would be detected even if a future edit introduced one;
3. the risk engine vetoes ``is_defined_risk=False`` outright.

A short-premium strategy's failure mode is that it wins small many times and
loses large once. Defined risk is what converts "loses large once" into a number
the position sizer can work with.

**When this plugin declines to trade, and why.**

* ``min_iv_rv_ratio`` — selling premium only makes sense when premium is rich.
  Selling cheap volatility is the single worst trade in the book.
* ``event: [normal]`` in the regime filter — this strategy is deliberately *not*
  traded into a binary event. Elevated pre-event IV looks like an opportunity
  and is usually a fair price for a gap the range assumption cannot survive.
* ``min_credit_to_width`` — too little credit for the risk taken.
* ``max_credit_to_width`` — an unusually large credit means the market disagrees
  with the range thesis, and it is generally right.
"""

from __future__ import annotations

from imperalx.data.schemas import MarketState, OptionContract, OptionRight, OrderSide
from imperalx.logging import get_logger
from imperalx.options import liquidity as liq
from imperalx.options.chain import ChainAnalyzer, ChainView
from imperalx.strategies.base import Strategy, StrategyContext
from imperalx.strategies.edge import (
    estimate_edge,
    forecast_volatility,
    transaction_cost_ratio,
)
from imperalx.strategies.models import StrategyCandidate, build_candidate

log = get_logger("strategies.defined_risk_range")


class DefinedRiskRange(Strategy):
    """Iron condor: short an inner strangle, long an outer strangle."""

    key = "defined_risk_range"
    direction = "volatility_short"

    def name(self) -> str:
        return self.key

    # ---- applicability ---------------------------------------------------

    def supports(self, market_state: MarketState) -> bool:
        if not market_state.has_chain or not self.regime_allows(market_state):
            return False

        vol = market_state.volatility
        if vol.realized_volatility is None or vol.implied_volatility is None:
            self.log.debug(
                "short premium needs both IV and RV; refusing",
                symbol=market_state.symbol,
            )
            return False

        ratio = vol.iv_rv_ratio
        min_ratio = float(self.spec.params.get("min_iv_rv_ratio", 1.20))
        if ratio is None or ratio < min_ratio:
            self.log.debug(
                "premium not rich enough to sell",
                symbol=market_state.symbol,
                iv_rv=round(ratio, 3) if ratio else None,
                min=min_ratio,
            )
            return False

        # Belt and braces: the regime filter already excludes event windows, but
        # an event inside the expiration window is disqualifying regardless of
        # how the regime happened to be labelled.
        if market_state.event is not None and market_state.event.importance >= 0.5:
            self.log.debug(
                "declining short premium into a material event",
                symbol=market_state.symbol,
                importance=market_state.event.importance,
            )
            return False
        return True

    # ---- generation ------------------------------------------------------

    def generate_candidates(self, context: StrategyContext) -> list[StrategyCandidate]:
        view = context.chain_view
        ms = context.market_state
        spot = context.spot

        base_short_delta = float(context.param("short_delta", 0.20))
        wing_pct = float(context.param("wing_width_pct_of_spot", 0.04))
        min_ctw = float(context.param("min_credit_to_width", 0.18))
        max_ctw = float(context.param("max_credit_to_width", 0.50))

        forecast = forecast_volatility(
            ms.volatility.realized_volatility, ms.volatility.implied_volatility
        )
        if forecast is None or view.dte <= 0:
            return []

        analyzer = ChainAnalyzer(self.config)
        implied = ms.volatility.implied_volatility
        candidates: list[StrategyCandidate] = []

        for short_delta in sorted(
            {round(base_short_delta + d, 3) for d in (-0.05, 0.0, 0.05, 0.10)}
        ):
            if not 0.05 < short_delta < 0.40:
                continue
            short_put = analyzer.contract_at_delta(
                view, short_delta, OptionRight.PUT, 0.05, implied
            )
            short_call = analyzer.contract_at_delta(
                view, short_delta, OptionRight.CALL, 0.05, implied
            )
            if short_put is None or short_call is None:
                continue
            if not (short_put.strike < spot < short_call.strike):
                continue

            wing_width = wing_pct * spot
            long_put = self._wing(
                view,
                OptionRight.PUT,
                short_put.strike - wing_width,
                below=True,
                reference=short_put.strike,
            )
            long_call = self._wing(
                view,
                OptionRight.CALL,
                short_call.strike + wing_width,
                below=False,
                reference=short_call.strike,
            )
            if long_put is None or long_call is None:
                self.log.debug("wings unavailable; refusing to build an undefined-risk structure")
                continue

            candidate = self._build(
                context,
                view,
                long_put,
                short_put,
                short_call,
                long_call,
                forecast,
                short_delta,
                min_ctw,
                max_ctw,
            )
            if candidate is not None:
                candidates.append(candidate)

        cap = self.config.strategies_runtime.max_candidates_per_strategy
        candidates.sort(key=lambda c: -c.expected_edge)
        return candidates[:cap]

    def _wing(
        self, view: ChainView, right: OptionRight, target: float, below: bool, reference: float
    ) -> OptionContract | None:
        pool = view.puts if right is OptionRight.PUT else view.calls
        eligible = [
            c
            for c in pool
            if c.is_quoted and ((c.strike < reference) if below else (c.strike > reference))
        ]
        if not eligible:
            return None
        return min(eligible, key=lambda c: abs(c.strike - target))

    def _build(
        self,
        context: StrategyContext,
        view: ChainView,
        long_put: OptionContract,
        short_put: OptionContract,
        short_call: OptionContract,
        long_call: OptionContract,
        forecast: float,
        short_delta: float,
        min_credit_to_width: float,
        max_credit_to_width: float,
    ) -> StrategyCandidate | None:
        ms = context.market_state
        spot = context.spot
        contracts = [long_put, short_put, short_call, long_call]

        structure_liq = liq.score_structure(contracts, self.config.options.liquidity)
        legs = [
            self.build_leg(long_put, OrderSide.BUY, 1, structure_liq.score),
            self.build_leg(short_put, OrderSide.SELL, 1, structure_liq.score),
            self.build_leg(short_call, OrderSide.SELL, 1, structure_liq.score),
            self.build_leg(long_call, OrderSide.BUY, 1, structure_liq.score),
        ]

        fees = self.fees_for_structure(len(legs))
        # ``cash_flow`` is negative for buys and positive for sells, so the sum is
        # the net cash received. Divide by the multiplier to get a per-share credit.
        multiplier_ = self.config.strategies_runtime.contract_multiplier
        credit = sum(leg.cash_flow for leg in legs) / multiplier_
        if credit <= 0:
            self.log.debug("condor prices as a debit; refusing")
            return None

        put_width = short_put.strike - long_put.strike
        call_width = long_call.strike - short_call.strike
        width = max(put_width, call_width)
        if width <= 0:
            return None

        credit_to_width = credit / width
        if credit_to_width < min_credit_to_width:
            self.log.debug(
                "credit too small for the width",
                ctw=round(credit_to_width, 3),
                min=min_credit_to_width,
            )
            return None
        if credit_to_width > max_credit_to_width:
            self.log.debug(
                "credit unusually large — the market disagrees with the range thesis",
                ctw=round(credit_to_width, 3),
                max=max_credit_to_width,
            )
            return None

        multiplier = self.config.strategies_runtime.contract_multiplier
        edge = estimate_edge(
            legs, spot, forecast, view.dte, drift=0.0, fees=fees, multiplier=multiplier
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
                "short_delta": short_delta,
                "short_put_strike": short_put.strike,
                "short_call_strike": short_call.strike,
                "long_put_strike": long_put.strike,
                "long_call_strike": long_call.strike,
                "put_width": round(put_width, 4),
                "call_width": round(call_width, 4),
                "credit": round(credit, 4),
                "credit_to_width": round(credit_to_width, 4),
                "range_width_pct": round((short_call.strike - short_put.strike) / spot, 5)
                if spot > 0
                else 0.0,
                "iv_rv_ratio": round(ms.volatility.iv_rv_ratio, 4)
                if ms.volatility.iv_rv_ratio
                else None,
                "probability_of_profit": round(edge.probability_of_profit, 4),
                "forecast_vol": round(forecast, 4),
            },
        )

        # The payoff engine is the authority on defined risk. If it disagrees
        # with this plugin's intent, the plugin is wrong — drop the candidate.
        if not candidate.is_defined_risk:
            self.log.error(
                "structure evaluated as undefined-risk; dropping",
                strategy=self.key,
                legs=[leg.symbol for leg in legs],
            )
            return None

        warnings: list[str] = []
        if structure_liq.score < 0.5:
            warnings.append("four-leg structure with weak liquidity is hard to exit")
        if ms.event is not None:
            warnings.append(f"an event is on the calendar ({ms.event.event_type})")

        return candidate.model_copy(
            update={
                "rationale": (
                    f"selling the {short_put.strike:g}/{short_call.strike:g} range "
                    f"({candidate.metadata['range_width_pct']:.1%} of spot wide)",
                    f"wings at {long_put.strike:g}/{long_call.strike:g} cap the loss at "
                    f"{candidate.max_loss:.0f} per contract",
                    f"credit {credit:.2f} on a {width:g} width = {credit_to_width:.0%} of width",
                    f"IV/RV {candidate.metadata['iv_rv_ratio']} — selling premium priced above realized",
                    f"model P(profit) {edge.probability_of_profit:.0%}",
                ),
                "warnings": tuple(warnings),
            }
        )

    # ---- characterisation -------------------------------------------------

    def estimate_payoff(self, candidate: StrategyCandidate) -> dict[str, float]:
        meta = candidate.metadata
        return {
            "credit": float(meta.get("credit", -candidate.net_debit)),
            "max_profit": candidate.max_profit if candidate.max_profit != float("inf") else 0.0,
            "max_loss": candidate.max_loss,
            "put_width": float(meta.get("put_width", 0.0)),
            "call_width": float(meta.get("call_width", 0.0)),
            "credit_to_width": float(meta.get("credit_to_width", 0.0)),
            "range_width_pct": float(meta.get("range_width_pct", 0.0)),
            "probability_of_profit": float(meta.get("probability_of_profit", 0.0)),
        }

    def estimate_risk(self, candidate: StrategyCandidate) -> dict[str, float]:
        return {
            "max_loss": candidate.max_loss,
            "is_defined_risk": 1.0 if candidate.is_defined_risk else 0.0,
            "short_leg_count": float(sum(1 for leg in candidate.legs if not leg.is_long)),
            "net_vega": candidate.net_vega or 0.0,
            "net_delta": candidate.net_delta or 0.0,
            "assignment_risk_on_short_legs": 1.0,
            "gap_risk": 1.0,  # the failure mode this structure is most exposed to
            "days_to_expiration": float(candidate.days_to_expiration),
        }

    def score(self, candidate: StrategyCandidate, market_state: MarketState) -> float:
        return candidate.expected_edge


__all__ = ["DefinedRiskRange"]
