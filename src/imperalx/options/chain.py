"""Option-chain analysis: expiration and strike selection.

The Options Analyzer's job is to hand strategy plugins a *usable* slice of the
chain — the right expiration, liquid strikes, deltas resolved to real contracts.
It never chooses a structure and never scores one.

Spec §14 is explicit about the failure mode to avoid: *never select contracts
merely because they have the highest theoretical payoff.*  Every selector here
resolves to a contract that is actually quoted, and records why it picked what
it picked.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date, datetime

from imperalx.config import AppConfig
from imperalx.data.schemas import (
    EventData,
    LiquidityMetrics,
    OptionChain,
    OptionContract,
    OptionRight,
)
from imperalx.errors import OptionChainError
from imperalx.logging import get_logger
from imperalx.options import liquidity as liq
from imperalx.options.greeks import delta_to_strike, year_fraction

log = get_logger("options.chain")


@dataclass(frozen=True, slots=True)
class ExpirationChoice:
    expiration: date
    dte: int
    reason: str
    covers_event: bool
    contract_count: int
    liquid_contract_count: int


@dataclass(frozen=True, slots=True)
class ChainView:
    """A filtered, analysed slice of one chain at one expiration."""

    underlying: str
    asof: datetime
    underlying_price: float
    expiration: date
    dte: int
    calls: tuple[OptionContract, ...]
    puts: tuple[OptionContract, ...]
    liquidity: LiquidityMetrics
    covers_event: bool
    selection_reason: str

    @property
    def strikes(self) -> list[float]:
        return sorted({c.strike for c in (*self.calls, *self.puts)})

    def call_at(self, strike: float) -> OptionContract | None:
        return _nearest(self.calls, strike)

    def put_at(self, strike: float) -> OptionContract | None:
        return _nearest(self.puts, strike)

    def atm_call(self) -> OptionContract | None:
        return _nearest(self.calls, self.underlying_price)

    def atm_put(self) -> OptionContract | None:
        return _nearest(self.puts, self.underlying_price)

    def is_usable(self) -> bool:
        return bool(self.calls) and bool(self.puts)

    def summary(self) -> dict[str, object]:
        return {
            "underlying": self.underlying,
            "expiration": self.expiration.isoformat(),
            "dte": self.dte,
            "calls": len(self.calls),
            "puts": len(self.puts),
            "strike_range": [min(self.strikes), max(self.strikes)] if self.strikes else [],
            "liquidity_score": self.liquidity.score,
            "covers_event": self.covers_event,
            "selection_reason": self.selection_reason,
        }


class ChainAnalyzer:
    """Turns a raw :class:`OptionChain` into decision-ready :class:`ChainView` s."""

    def __init__(self, config: AppConfig) -> None:
        self.config = config
        self.opts = config.options

    # ---- expiration selection -------------------------------------------

    def rank_expirations(
        self, chain: OptionChain, asof: date, event: EventData | None = None
    ) -> list[ExpirationChoice]:
        """All viable expirations, best first.

        Ranking prefers, in order: covering the event (when one exists and the
        config requires it), proximity to ``prefer_dte``, and having enough
        liquid contracts to build a structure from.
        """
        cfg = self.opts.expirations
        event_date = event.event_timestamp.date() if event else None
        choices: list[ExpirationChoice] = []

        for expiration in chain.expirations:
            dte = (expiration - asof).days
            if not (cfg.min_dte <= dte <= cfg.max_dte):
                continue
            contracts = chain.for_expiration(expiration)
            # Only a *count* of usable contracts is needed to rank expirations,
            # so use the cheap `is_quoted` test rather than scoring every
            # contract in the chain — full liquidity scoring happens once, on
            # the structure that is actually chosen.
            liquid = [c for c in contracts if c.is_quoted]
            covers_event = event_date is not None and expiration >= event_date
            if cfg.require_expiry_after_event and event_date is not None and not covers_event:
                continue
            reason = (
                f"dte={dte} (target {cfg.prefer_dte})"
                + (", covers event" if covers_event else "")
                + f", {len(liquid)}/{len(contracts)} contracts quoted"
            )
            choices.append(
                ExpirationChoice(
                    expiration=expiration,
                    dte=dte,
                    reason=reason,
                    covers_event=covers_event,
                    contract_count=len(contracts),
                    liquid_contract_count=len(liquid),
                )
            )

        if not choices:
            return []

        def sort_key(c: ExpirationChoice) -> tuple[int, int, int]:
            return (
                0 if (event_date is None or c.covers_event) else 1,
                abs(c.dte - cfg.prefer_dte),
                -c.liquid_contract_count,
            )

        return sorted(choices, key=sort_key)

    def select_expiration(
        self, chain: OptionChain, asof: date, event: EventData | None = None
    ) -> ExpirationChoice:
        ranked = self.rank_expirations(chain, asof, event)
        if not ranked:
            raise OptionChainError(
                "no expiration satisfies the configured DTE window",
                underlying=chain.underlying,
                asof=str(asof),
                min_dte=self.opts.expirations.min_dte,
                max_dte=self.opts.expirations.max_dte,
                available=[e.isoformat() for e in chain.expirations],
            )
        return ranked[0]

    # ---- building a view -------------------------------------------------

    def build_view(
        self,
        chain: OptionChain,
        asof: datetime,
        event: EventData | None = None,
        expiration: date | None = None,
    ) -> ChainView:
        asof_date = asof.date()
        if expiration is not None:
            dte = (expiration - asof_date).days
            choice = ExpirationChoice(
                expiration=expiration,
                dte=dte,
                reason="explicitly requested",
                covers_event=bool(event and expiration >= event.event_timestamp.date()),
                contract_count=len(chain.for_expiration(expiration)),
                liquid_contract_count=0,
            )
        else:
            choice = self.select_expiration(chain, asof_date, event)

        spot = chain.underlying_price
        band = self.opts.strikes.moneyness_band
        lo, hi = spot * (1 - band), spot * (1 + band)
        cap = self.opts.strikes.max_strikes_per_side

        calls = [c for c in chain.calls(choice.expiration) if lo <= c.strike <= hi and c.is_quoted]
        puts = [p for p in chain.puts(choice.expiration) if lo <= p.strike <= hi and p.is_quoted]
        calls = _cap_around(calls, spot, cap)
        puts = _cap_around(puts, spot, cap)

        if not calls or not puts:
            raise OptionChainError(
                "expiration has no quoted contracts inside the strike band",
                underlying=chain.underlying,
                expiration=choice.expiration.isoformat(),
                calls=len(calls),
                puts=len(puts),
                band=band,
            )

        atm_pair = [c for c in (_nearest(calls, spot), _nearest(puts, spot)) if c is not None]
        view_liquidity = liq.score_structure(atm_pair, self.opts.liquidity)

        log.debug(
            "chain view built",
            underlying=chain.underlying,
            expiration=str(choice.expiration),
            calls=len(calls),
            puts=len(puts),
            liquidity=view_liquidity.score,
        )
        return ChainView(
            underlying=chain.underlying,
            asof=asof,
            underlying_price=spot,
            expiration=choice.expiration,
            dte=choice.dte,
            calls=tuple(calls),
            puts=tuple(puts),
            liquidity=view_liquidity,
            covers_event=choice.covers_event,
            selection_reason=choice.reason,
        )

    # ---- strike selection ------------------------------------------------

    def contract_at_delta(
        self,
        view: ChainView,
        target_delta: float,
        right: OptionRight,
        fallback_moneyness: float | None = None,
        implied_vol: float | None = None,
    ) -> OptionContract | None:
        """Resolve a delta target to a real, quoted contract.

        Three routes, in order:
          1. the chain's own deltas (most accurate — they are the broker's);
          2. a Black–Scholes strike from ``implied_vol``, then nearest strike;
          3. a fixed moneyness offset.
        The route used is logged, because a delta target met by route 3 is a
        much weaker claim than one met by route 1.
        """
        pool = list(view.calls if right is OptionRight.CALL else view.puts)
        if not pool:
            return None

        with_delta = [c for c in pool if c.greeks.delta is not None]
        if with_delta:
            return min(
                with_delta, key=lambda c: abs(abs(c.greeks.delta or 0.0) - abs(target_delta))
            )

        if implied_vol and implied_vol > 0 and view.dte > 0:
            strike = delta_to_strike(
                abs(target_delta),
                view.underlying_price,
                year_fraction(view.dte),
                self.config.volatility.implied.risk_free_rate,
                implied_vol,
                right,
                self.config.volatility.implied.dividend_yield,
            )
            log.debug(
                "delta resolved via black-scholes", target=target_delta, strike=round(strike, 2)
            )
            return _nearest(pool, strike)

        if fallback_moneyness is not None:
            sign = 1.0 if right is OptionRight.CALL else -1.0
            target_strike = view.underlying_price * (1.0 + sign * abs(fallback_moneyness))
            log.debug(
                "delta resolved via moneyness fallback",
                target=target_delta,
                strike=round(target_strike, 2),
            )
            return _nearest(pool, target_strike)

        return None

    def strike_ladder(
        self, view: ChainView, right: OptionRight, around: float, count: int
    ) -> list[OptionContract]:
        """``count`` quoted contracts nearest ``around``, ascending by strike."""
        pool = list(view.calls if right is OptionRight.CALL else view.puts)
        nearest = sorted(pool, key=lambda c: abs(c.strike - around))[:count]
        return sorted(nearest, key=lambda c: c.strike)


# ---------------------------------------------------------------------------


def _nearest(
    contracts: tuple[OptionContract, ...] | list[OptionContract], strike: float
) -> OptionContract | None:
    if not contracts:
        return None
    return min(contracts, key=lambda c: abs(c.strike - strike))


def _cap_around(contracts: list[OptionContract], spot: float, cap: int) -> list[OptionContract]:
    if len(contracts) <= cap:
        return sorted(contracts, key=lambda c: c.strike)
    nearest = sorted(contracts, key=lambda c: abs(c.strike - spot))[:cap]
    return sorted(nearest, key=lambda c: c.strike)


__all__ = ["ChainAnalyzer", "ChainView", "ExpirationChoice"]
