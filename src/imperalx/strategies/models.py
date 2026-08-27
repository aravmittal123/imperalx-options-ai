"""Strategy candidate models and the payoff engine.

The central object is :class:`StrategyCandidate` — a fully-specified, priced,
risk-quantified trade proposal.  Two properties make the whole architecture
work:

1. **Every number on it is computed here, from quotes.**  ``max_loss``,
   ``max_profit``, ``break_evens`` and the payoff curve come from
   :func:`analyze_payoff`, which walks the actual legs.  The LLM cannot author
   them (spec §16, §24) because there is no code path by which it could.

2. **Defined risk is a checked property, not a claim.**  ``is_defined_risk``
   is derived from leg structure — an unhedged short option makes it ``False``,
   and the risk engine vetoes on that. A strategy plugin cannot assert
   otherwise.

The payoff engine evaluates the structure at expiration across a price grid.
That is exact for European-style index options held to expiry, and an
approximation for anything closed early — which the backtester handles
separately by re-pricing legs at the exit date.
"""

from __future__ import annotations

import uuid
from datetime import date, datetime
from typing import Any, Literal

import numpy as np
from pydantic import BaseModel, ConfigDict, Field, computed_field

from imperalx.data.schemas import (
    OptionContract,
    OptionRight,
    OrderSide,
    PositionIntent,
    RegimeState,
)
from imperalx.errors import CalculationError

Direction = Literal["bullish", "bearish", "neutral", "volatility_long", "volatility_short"]


class OptionLeg(BaseModel):
    """One leg of a structure (spec §30).

    Quantity is always positive; direction lives in ``side``/``position_intent``.
    Mixing the two is a classic source of sign errors in P&L.
    """

    model_config = ConfigDict(extra="forbid", frozen=True)

    symbol: str  # OCC symbol
    underlying: str
    expiration: date
    strike: float = Field(gt=0)
    right: OptionRight
    side: OrderSide
    quantity: int = Field(gt=0)
    position_intent: PositionIntent
    multiplier: int = 100

    entry_price: float = Field(ge=0)  # per share, what we expect to pay/receive
    mid_price: float = Field(ge=0)  # per share, reference mid at decision time
    implied_volatility: float | None = None
    delta: float | None = None
    vega: float | None = None
    theta: float | None = None

    @computed_field  # type: ignore[prop-decorator]
    @property
    def signed_quantity(self) -> int:
        return self.quantity if self.side is OrderSide.BUY else -self.quantity

    @computed_field  # type: ignore[prop-decorator]
    @property
    def cash_flow(self) -> float:
        """Dollar cash flow at entry. Negative = paid out (debit)."""
        sign = -1.0 if self.side is OrderSide.BUY else 1.0
        return sign * self.entry_price * self.quantity * self.multiplier

    @property
    def is_long(self) -> bool:
        return self.side is OrderSide.BUY

    def intrinsic_at(self, spot: float) -> float:
        if self.right is OptionRight.CALL:
            return max(0.0, spot - self.strike)
        return max(0.0, self.strike - spot)

    def value_at_expiry(self, spot: float) -> float:
        """Dollar value of this leg at expiration (signed by side)."""
        return self.signed_quantity * self.intrinsic_at(spot) * self.multiplier

    def describe(self) -> str:
        verb = "long" if self.is_long else "short"
        return (
            f"{verb} {self.quantity}x {self.strike:g} {self.right.value} @ {self.entry_price:.2f}"
        )

    @classmethod
    def from_contract(
        cls,
        contract: OptionContract,
        side: OrderSide,
        quantity: int,
        entry_price: float,
        opening: bool = True,
    ) -> OptionLeg:
        if side is OrderSide.BUY:
            intent = PositionIntent.BUY_TO_OPEN if opening else PositionIntent.BUY_TO_CLOSE
        else:
            intent = PositionIntent.SELL_TO_OPEN if opening else PositionIntent.SELL_TO_CLOSE
        return cls(
            symbol=contract.symbol,
            underlying=contract.underlying,
            expiration=contract.expiration,
            strike=contract.strike,
            right=contract.right,
            side=side,
            quantity=quantity,
            position_intent=intent,
            multiplier=contract.multiplier,
            entry_price=round(entry_price, 4),
            mid_price=round(contract.mid, 4),
            implied_volatility=contract.implied_volatility,
            delta=contract.greeks.delta,
            vega=contract.greeks.vega,
            theta=contract.greeks.theta,
        )


class PayoffProfile(BaseModel):
    """Expiration payoff of a structure, computed from its legs."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    net_debit: float  # positive = we pay, negative = we receive
    max_loss: float = Field(ge=0)
    max_profit: float  # may be +inf for uncapped-upside structures
    break_evens: tuple[float, ...]
    prices: tuple[float, ...]
    payoffs: tuple[float, ...]
    is_defined_risk: bool
    unbounded_loss: bool

    @computed_field  # type: ignore[prop-decorator]
    @property
    def reward_to_risk(self) -> float:
        if self.max_loss <= 0:
            return float("inf")
        if self.max_profit == float("inf"):
            return float("inf")
        return self.max_profit / self.max_loss

    def payoff_at(self, spot: float) -> float:
        return float(np.interp(spot, self.prices, self.payoffs))


def analyze_payoff(
    legs: list[OptionLeg],
    spot: float,
    *,
    grid_width: float = 0.60,
    grid_points: int = 401,
    fees: float = 0.0,
) -> PayoffProfile:
    """Compute the expiration payoff profile of a structure.

    Loss is treated as **unbounded** when net short option exposure exists
    outside the price grid — checked by extrapolating the payoff slope at both
    ends rather than by pattern-matching strategy names.  A structure whose
    payoff is still falling at the edge of a ±60% grid is not defined-risk, and
    the risk engine will refuse it.
    """
    if not legs:
        raise CalculationError("cannot analyze an empty structure")
    if spot <= 0:
        raise CalculationError("spot must be positive", spot=spot)

    lo, hi = spot * (1 - grid_width), spot * (1 + grid_width)
    prices = np.linspace(max(0.01, lo), hi, grid_points)

    entry_cash = sum(leg.cash_flow for leg in legs)  # negative for a debit
    net_debit = -entry_cash  # positive for a debit

    # Vectorised across the whole price grid: a Python loop over
    # (grid points x legs) is the single hottest path in candidate generation,
    # and every strategy builds several candidates per decision.
    payoffs = np.zeros_like(prices)
    for leg in legs:
        if leg.right is OptionRight.CALL:
            intrinsic = np.maximum(0.0, prices - leg.strike)
        else:
            intrinsic = np.maximum(0.0, leg.strike - prices)
        payoffs += leg.signed_quantity * intrinsic * leg.multiplier
    payoffs = payoffs + entry_cash - fees

    # --- tail behaviour: slope at each end of the grid ---
    left_slope = float(payoffs[1] - payoffs[0])
    right_slope = float(payoffs[-1] - payoffs[-2])
    downside_unbounded = left_slope > 1e-6  # payoff rising as price falls further
    upside_unbounded = right_slope > 1e-6

    net_short_calls = -sum(leg.signed_quantity for leg in legs if leg.right is OptionRight.CALL)
    net_short_puts = -sum(leg.signed_quantity for leg in legs if leg.right is OptionRight.PUT)
    loss_unbounded_up = net_short_calls > 0
    loss_unbounded_down = net_short_puts > 0

    grid_max_loss = float(-np.min(payoffs))
    grid_max_profit = float(np.max(payoffs))

    unbounded_loss = bool(loss_unbounded_up or loss_unbounded_down)
    max_loss = float("inf") if unbounded_loss else max(0.0, grid_max_loss)
    max_profit = float("inf") if (downside_unbounded or upside_unbounded) else grid_max_profit

    break_evens = _find_break_evens(prices, payoffs)

    return PayoffProfile(
        net_debit=round(net_debit, 4),
        max_loss=0.0 if max_loss == float("inf") else round(max_loss, 4),
        max_profit=max_profit if max_profit == float("inf") else round(max_profit, 4),
        break_evens=break_evens,
        prices=tuple(round(float(p), 4) for p in prices),
        payoffs=tuple(round(float(v), 4) for v in payoffs),
        is_defined_risk=not unbounded_loss,
        unbounded_loss=unbounded_loss,
    )


def _find_break_evens(prices: np.ndarray, payoffs: np.ndarray) -> tuple[float, ...]:
    """Zero crossings of the payoff curve, linearly interpolated."""
    out: list[float] = []
    for i in range(len(payoffs) - 1):
        a, b = float(payoffs[i]), float(payoffs[i + 1])
        if a == 0.0:
            out.append(float(prices[i]))
        elif a * b < 0:
            t = a / (a - b)
            out.append(float(prices[i] + t * (prices[i + 1] - prices[i])))
    return tuple(round(v, 4) for v in sorted(set(out)))


class StrategyCandidate(BaseModel):
    """A fully-specified, priced trade proposal (spec §16).

    ``contracts`` is the *proposed* size.  The risk engine may reduce it, and
    only the risk engine's ``max_position_size`` reaches the execution layer.
    """

    model_config = ConfigDict(extra="forbid", frozen=True)

    candidate_id: str = Field(default_factory=lambda: uuid.uuid4().hex[:12])
    strategy: str
    symbol: str
    asof: datetime
    expiration: date
    direction: Direction
    legs: tuple[OptionLeg, ...]
    contracts: int = Field(default=1, gt=0)

    # ---- computed by the payoff engine, per 1 contract ----
    net_debit: float
    max_loss: float = Field(ge=0)
    max_profit: float
    break_evens: tuple[float, ...]
    is_defined_risk: bool

    # ---- market context at proposal time ----
    underlying_price: float = Field(gt=0)
    implied_volatility: float | None = None
    realized_volatility: float | None = None
    expected_move_pct: float | None = None
    required_move_pct: float | None = None
    days_to_expiration: int = Field(ge=0)

    # ---- scoring inputs (0..1 unless noted) ----
    expected_edge: float = 0.0  # signed; not bounded to [0,1]
    liquidity_score: float = Field(default=0.0, ge=0, le=1)
    regime_fit_score: float = Field(default=0.0, ge=0, le=1)
    historical_score: float = Field(default=0.5, ge=0, le=1)
    transaction_cost_score: float = Field(default=0.0, ge=0, le=1)
    risk_efficiency_score: float = Field(default=0.0, ge=0, le=1)
    historical_sample_size: int = 0

    # ---- final scores, set by the scorer ----
    score: float = Field(default=0.0, ge=0, le=1)
    confidence: float = Field(default=0.0, ge=0, le=1)

    # ---- provenance ----
    thesis: str = ""
    rationale: tuple[str, ...] = ()
    regime_label: str = ""
    estimated_fees: float = 0.0
    warnings: tuple[str, ...] = ()
    metadata: dict[str, Any] = Field(default_factory=dict)

    # ---- derived ----

    @computed_field  # type: ignore[prop-decorator]
    @property
    def total_max_loss(self) -> float:
        return self.max_loss * self.contracts

    @computed_field  # type: ignore[prop-decorator]
    @property
    def total_cost(self) -> float:
        """Cash outlay for the proposed size, including fees."""
        return self.net_debit * self.contracts + self.estimated_fees

    @computed_field  # type: ignore[prop-decorator]
    @property
    def reward_to_risk(self) -> float:
        if self.max_loss <= 0:
            return float("inf")
        if self.max_profit == float("inf"):
            return float("inf")
        return round(self.max_profit / self.max_loss, 4)

    @property
    def leg_count(self) -> int:
        return len(self.legs)

    @property
    def has_short_legs(self) -> bool:
        return any(not leg.is_long for leg in self.legs)

    @property
    def net_delta(self) -> float | None:
        deltas = [leg.delta for leg in self.legs]
        if any(d is None for d in deltas):
            return None
        return sum(
            (d or 0.0) * leg.signed_quantity for d, leg in zip(deltas, self.legs, strict=True)
        )

    @property
    def net_vega(self) -> float | None:
        vegas = [leg.vega for leg in self.legs]
        if any(v is None for v in vegas):
            return None
        return sum(
            (v or 0.0) * leg.signed_quantity for v, leg in zip(vegas, self.legs, strict=True)
        )

    def with_size(self, contracts: int) -> StrategyCandidate:
        return self.model_copy(update={"contracts": max(1, contracts)})

    def with_scores(self, **scores: float) -> StrategyCandidate:
        return self.model_copy(update=scores)

    def describe(self) -> str:
        legs = "; ".join(leg.describe() for leg in self.legs)
        kind = "debit" if self.net_debit > 0 else "credit"
        return (
            f"{self.strategy} on {self.symbol} exp {self.expiration} "
            f"({self.days_to_expiration}d): {legs} — net {kind} {abs(self.net_debit):.2f}"
        )

    def to_audit(self) -> dict[str, Any]:
        """Compact, JSON-safe view for the audit log and the dashboard."""
        return {
            "candidate_id": self.candidate_id,
            "strategy": self.strategy,
            "symbol": self.symbol,
            "expiration": self.expiration.isoformat(),
            "direction": self.direction,
            "contracts": self.contracts,
            "legs": [
                {
                    "symbol": leg.symbol,
                    "side": str(leg.side),
                    "strike": leg.strike,
                    "right": str(leg.right),
                    "quantity": leg.quantity,
                    "intent": str(leg.position_intent),
                    "price": leg.entry_price,
                }
                for leg in self.legs
            ],
            "net_debit": self.net_debit,
            "max_loss": self.max_loss,
            "max_profit": None if self.max_profit == float("inf") else self.max_profit,
            "break_evens": list(self.break_evens),
            "is_defined_risk": self.is_defined_risk,
            "reward_to_risk": None if self.reward_to_risk == float("inf") else self.reward_to_risk,
            "expected_edge": round(self.expected_edge, 5),
            "liquidity_score": self.liquidity_score,
            "regime_fit_score": self.regime_fit_score,
            "historical_score": self.historical_score,
            "historical_sample_size": self.historical_sample_size,
            "transaction_cost_score": self.transaction_cost_score,
            "risk_efficiency_score": self.risk_efficiency_score,
            "score": self.score,
            "confidence": self.confidence,
            "regime_label": self.regime_label,
            "warnings": list(self.warnings),
        }


def build_candidate(
    strategy: str,
    symbol: str,
    asof: datetime,
    expiration: date,
    direction: Direction,
    legs: list[OptionLeg],
    spot: float,
    regime: RegimeState | None = None,
    fees: float = 0.0,
    **extra: Any,
) -> StrategyCandidate:
    """Construct a candidate with its payoff analysed. The only sanctioned way
    for a strategy plugin to produce one."""
    profile = analyze_payoff(legs, spot, fees=fees)
    required_move = None
    if profile.break_evens and spot > 0:
        nearest = min(profile.break_evens, key=lambda b: abs(b - spot))
        required_move = abs(nearest - spot) / spot

    return StrategyCandidate(
        strategy=strategy,
        symbol=symbol.upper(),
        asof=asof,
        expiration=expiration,
        direction=direction,
        legs=tuple(legs),
        net_debit=profile.net_debit,
        max_loss=profile.max_loss,
        max_profit=profile.max_profit,
        break_evens=profile.break_evens,
        is_defined_risk=profile.is_defined_risk,
        underlying_price=spot,
        days_to_expiration=max(0, (expiration - asof.date()).days),
        required_move_pct=required_move,
        regime_label=regime.label if regime else "",
        estimated_fees=fees,
        **extra,
    )


__all__ = [
    "Direction",
    "OptionLeg",
    "PayoffProfile",
    "StrategyCandidate",
    "analyze_payoff",
    "build_candidate",
]
