"""Canonical typed domain models (spec §10).

Every agent, engine and provider speaks these types.  Raw strings and untyped
dicts must not cross a module boundary — if a value matters to a decision it
gets a field here, so that it can be validated once and audited later.

Nothing in this module performs I/O or strategy logic; it is pure data.
"""

from __future__ import annotations

import math
from datetime import date, datetime
from enum import StrEnum
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, computed_field, field_validator

# ---------------------------------------------------------------------------
# Enumerations
# ---------------------------------------------------------------------------


class TrendState(StrEnum):
    BULLISH = "bullish"
    BEARISH = "bearish"
    NEUTRAL = "neutral"


class VolatilityRegime(StrEnum):
    LOW = "low"
    NORMAL = "normal"
    HIGH = "high"


class EventRegime(StrEnum):
    NORMAL = "normal"
    EVENT_ACTIVE = "event_active"


class MarketCondition(StrEnum):
    TRENDING = "trending"
    RANGE_BOUND = "range_bound"
    TRANSITIONAL = "transitional"


class EventType(StrEnum):
    EARNINGS = "earnings"
    MACRO = "macro"
    FED = "fed"
    CPI = "cpi"
    JOBS = "jobs"
    PRODUCT = "product"
    UNKNOWN = "unknown"


class OptionRight(StrEnum):
    CALL = "call"
    PUT = "put"


class OrderSide(StrEnum):
    BUY = "buy"
    SELL = "sell"


class PositionIntent(StrEnum):
    BUY_TO_OPEN = "buy_to_open"
    BUY_TO_CLOSE = "buy_to_close"
    SELL_TO_OPEN = "sell_to_open"
    SELL_TO_CLOSE = "sell_to_close"


class Frozen(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


class Mutable(BaseModel):
    model_config = ConfigDict(extra="forbid")


# ---------------------------------------------------------------------------
# Market data
# ---------------------------------------------------------------------------


class Bar(Frozen):
    """One OHLCV bar. ``timestamp`` is the bar's *close* time."""

    symbol: str
    timestamp: datetime
    open: float = Field(gt=0)
    high: float = Field(gt=0)
    low: float = Field(gt=0)
    close: float = Field(gt=0)
    volume: float = Field(ge=0)
    vwap: float | None = None
    trade_count: int | None = None

    @field_validator("high")
    @classmethod
    def _high_is_highest(cls, v: float, info: Any) -> float:
        low = info.data.get("low")
        if low is not None and v < low:
            raise ValueError(f"high {v} < low {low}")
        return v

    @computed_field  # type: ignore[prop-decorator]
    @property
    def true_range_proxy(self) -> float:
        return self.high - self.low


class Quote(Frozen):
    """A two-sided quote for an underlying or an option contract."""

    symbol: str
    timestamp: datetime
    bid: float = Field(ge=0)
    ask: float = Field(ge=0)
    bid_size: int = Field(default=0, ge=0)
    ask_size: int = Field(default=0, ge=0)
    last: float | None = None

    @computed_field  # type: ignore[prop-decorator]
    @property
    def mid(self) -> float:
        if self.bid <= 0 and self.ask <= 0:
            return 0.0
        if self.bid <= 0:
            return self.ask
        if self.ask <= 0:
            return self.bid
        return (self.bid + self.ask) / 2.0

    @computed_field  # type: ignore[prop-decorator]
    @property
    def spread(self) -> float:
        return max(0.0, self.ask - self.bid)

    @computed_field  # type: ignore[prop-decorator]
    @property
    def spread_pct(self) -> float:
        """Spread as a fraction of mid. 1.0 when the quote is unusable."""
        mid = self.mid
        if mid <= 0:
            return 1.0
        return min(1.0, self.spread / mid)

    @property
    def is_tradeable(self) -> bool:
        return self.bid > 0 and self.ask > 0 and self.ask >= self.bid


class Greeks(Frozen):
    """Option sensitivities. All optional — providers vary in what they return."""

    delta: float | None = None
    gamma: float | None = None
    theta: float | None = None
    vega: float | None = None
    rho: float | None = None

    @property
    def is_complete(self) -> bool:
        return all(v is not None for v in (self.delta, self.gamma, self.theta, self.vega))


class OptionContract(Frozen):
    """A single option contract plus whatever market data we have for it."""

    symbol: str  # OCC symbol, e.g. SPY250117C00500000
    underlying: str
    expiration: date
    strike: float = Field(gt=0)
    right: OptionRight
    multiplier: int = 100

    quote: Quote | None = None
    open_interest: int = Field(default=0, ge=0)
    volume: int = Field(default=0, ge=0)
    implied_volatility: float | None = Field(default=None, ge=0)
    greeks: Greeks = Greeks()

    def dte(self, asof: date) -> int:
        """Calendar days to expiration."""
        return (self.expiration - asof).days

    def moneyness(self, spot: float) -> float:
        """``strike / spot - 1``.  Positive = strike above spot."""
        if spot <= 0:
            return 0.0
        return self.strike / spot - 1.0

    def intrinsic(self, spot: float) -> float:
        if self.right is OptionRight.CALL:
            return max(0.0, spot - self.strike)
        return max(0.0, self.strike - spot)

    @property
    def mid(self) -> float:
        return self.quote.mid if self.quote else 0.0

    @property
    def is_quoted(self) -> bool:
        return self.quote is not None and self.quote.is_tradeable


class LiquidityMetrics(Frozen):
    """Normalised 0..1 liquidity view of a contract or a whole structure."""

    score: float = Field(ge=0, le=1)
    worst_spread_pct: float = Field(ge=0)
    min_open_interest: int = Field(ge=0)
    min_volume: int = Field(ge=0)
    min_bid: float = Field(ge=0)
    notes: tuple[str, ...] = ()

    @property
    def is_acceptable(self) -> bool:
        """Cheap pre-filter only. The *authoritative* gate is the risk engine."""
        return self.score > 0.0


class OptionChain(Frozen):
    """All contracts retrieved for one underlying at one point in time."""

    underlying: str
    asof: datetime
    underlying_price: float = Field(gt=0)
    contracts: tuple[OptionContract, ...] = ()

    @property
    def expirations(self) -> list[date]:
        return sorted({c.expiration for c in self.contracts})

    def for_expiration(self, expiration: date) -> list[OptionContract]:
        return [c for c in self.contracts if c.expiration == expiration]

    def calls(self, expiration: date | None = None) -> list[OptionContract]:
        pool = self.for_expiration(expiration) if expiration else list(self.contracts)
        return sorted((c for c in pool if c.right is OptionRight.CALL), key=lambda c: c.strike)

    def puts(self, expiration: date | None = None) -> list[OptionContract]:
        pool = self.for_expiration(expiration) if expiration else list(self.contracts)
        return sorted((c for c in pool if c.right is OptionRight.PUT), key=lambda c: c.strike)

    def strikes(self, expiration: date) -> list[float]:
        return sorted({c.strike for c in self.for_expiration(expiration)})

    def get(self, expiration: date, strike: float, right: OptionRight) -> OptionContract | None:
        for c in self.contracts:
            if c.expiration == expiration and c.right is right and math.isclose(c.strike, strike):
                return c
        return None

    def is_empty(self) -> bool:
        return len(self.contracts) == 0


# ---------------------------------------------------------------------------
# Events
# ---------------------------------------------------------------------------


class EventData(Frozen):
    """A scheduled, market-moving event. Produced by the Event Agent."""

    symbol: str
    event_type: EventType
    event_timestamp: datetime
    importance: float = Field(ge=0, le=1)
    source: str = "unknown"
    description: str = ""
    confirmed: bool = False

    def days_until(self, asof: datetime) -> float:
        return (self.event_timestamp - asof).total_seconds() / 86400.0

    def is_active(self, asof: datetime, days_before: int, days_after: int) -> bool:
        delta = self.days_until(asof)
        return -float(days_after) <= delta <= float(days_before)


# ---------------------------------------------------------------------------
# Quant state
# ---------------------------------------------------------------------------


class VolatilityState(Frozen):
    """Everything the volatility engine computed for one symbol at one time."""

    symbol: str
    asof: datetime

    realized_volatility: float | None = Field(default=None, ge=0)
    realized_by_lookback: dict[int, float] = Field(default_factory=dict)
    realized_estimator: str = "close_to_close"

    implied_volatility: float | None = Field(default=None, ge=0)
    iv_by_expiration: dict[str, float] = Field(default_factory=dict)

    expected_move_pct: float | None = Field(default=None, ge=0)
    expected_move_abs: float | None = Field(default=None, ge=0)
    expected_move_method: str = "atm_straddle"

    term_structure_slope: float | None = None
    term_structure_state: Literal["contango", "backwardation", "flat", "unknown"] = "unknown"

    skew_25d: float | None = None
    skew_state: Literal["put_skew", "call_skew", "flat", "unknown"] = "unknown"

    iv_rank: float | None = Field(default=None, ge=0, le=1)
    notes: tuple[str, ...] = ()

    @computed_field  # type: ignore[prop-decorator]
    @property
    def iv_rv_ratio(self) -> float | None:
        if not self.implied_volatility or not self.realized_volatility:
            return None
        if self.realized_volatility <= 1e-9:
            return None
        return self.implied_volatility / self.realized_volatility

    @computed_field  # type: ignore[prop-decorator]
    @property
    def iv_rv_spread(self) -> float | None:
        if self.implied_volatility is None or self.realized_volatility is None:
            return None
        return self.implied_volatility - self.realized_volatility


class RegimeState(Frozen):
    """Deterministic regime classification (spec §12)."""

    symbol: str
    asof: datetime
    trend: TrendState = TrendState.NEUTRAL
    volatility: VolatilityRegime = VolatilityRegime.NORMAL
    event: EventRegime = EventRegime.NORMAL
    market_condition: MarketCondition = MarketCondition.TRANSITIONAL
    confidence: float = Field(default=0.5, ge=0, le=1)
    features: dict[str, float] = Field(default_factory=dict)
    rationale: tuple[str, ...] = ()

    @property
    def label(self) -> str:
        """Compact key used for regime-conditional performance bucketing."""
        return f"{self.trend}|{self.volatility}|{self.market_condition}|{self.event}"

    def as_dimensions(self) -> dict[str, str]:
        return {
            "trend": str(self.trend),
            "volatility": str(self.volatility),
            "market_condition": str(self.market_condition),
            "event": str(self.event),
        }


class PortfolioState(Frozen):
    """Point-in-time portfolio snapshot handed to the risk engine."""

    asof: datetime
    equity: float = Field(gt=0)
    cash: float = 0.0
    start_of_day_equity: float | None = None
    peak_equity: float | None = None

    open_positions: int = Field(default=0, ge=0)
    gross_exposure: float = Field(default=0.0, ge=0)  # sum of max_loss, in dollars
    positions_by_symbol: dict[str, int] = Field(default_factory=dict)
    positions_by_strategy: dict[str, int] = Field(default_factory=dict)
    positions_by_event: dict[str, int] = Field(default_factory=dict)
    positions_by_sector: dict[str, int] = Field(default_factory=dict)

    realized_pnl: float = 0.0
    unrealized_pnl: float = 0.0

    @computed_field  # type: ignore[prop-decorator]
    @property
    def drawdown(self) -> float:
        """Fraction below peak equity. 0.0 when at or above the high-water mark."""
        peak = self.peak_equity or self.equity
        if peak <= 0:
            return 0.0
        return max(0.0, (peak - self.equity) / peak)

    @computed_field  # type: ignore[prop-decorator]
    @property
    def exposure_pct(self) -> float:
        return self.gross_exposure / self.equity if self.equity > 0 else 0.0

    @computed_field  # type: ignore[prop-decorator]
    @property
    def daily_pnl_pct(self) -> float:
        sod = self.start_of_day_equity
        if not sod or sod <= 0:
            return 0.0
        return (self.equity - sod) / sod


# ---------------------------------------------------------------------------
# The canonical market state
# ---------------------------------------------------------------------------


class MarketState(Frozen):
    """The single object every downstream engine consumes (spec §10).

    Construction is the *only* place raw provider data is allowed to become
    domain data.  Once built it is frozen, so no agent can mutate the facts a
    later stage will be audited against.
    """

    symbol: str
    asof: datetime
    underlying_price: float = Field(gt=0)

    regime: RegimeState
    volatility: VolatilityState
    event: EventData | None = None
    chain: OptionChain | None = None

    bars: tuple[Bar, ...] = ()
    portfolio: PortfolioState | None = None
    liquidity: LiquidityMetrics | None = None
    sector: str = "unknown"
    metadata: dict[str, Any] = Field(default_factory=dict)

    # ---- convenience accessors used across engines ----

    @property
    def has_chain(self) -> bool:
        return self.chain is not None and not self.chain.is_empty()

    @property
    def has_event(self) -> bool:
        return self.event is not None

    @property
    def iv_rv_ratio(self) -> float | None:
        return self.volatility.iv_rv_ratio

    @property
    def expected_move_abs(self) -> float | None:
        return self.volatility.expected_move_abs

    @property
    def asof_date(self) -> date:
        return self.asof.date()

    def summary(self) -> dict[str, Any]:
        """Compact, JSON-safe view for the audit log and LLM prompts.

        Deliberately small: the LLM reasons over *this*, never over raw chains.
        """
        return {
            "symbol": self.symbol,
            "asof": self.asof.isoformat(),
            "underlying_price": round(self.underlying_price, 4),
            "regime": self.regime.as_dimensions(),
            "regime_confidence": round(self.regime.confidence, 3),
            "realized_volatility": _r(self.volatility.realized_volatility),
            "implied_volatility": _r(self.volatility.implied_volatility),
            "iv_rv_ratio": _r(self.volatility.iv_rv_ratio),
            "expected_move_pct": _r(self.volatility.expected_move_pct),
            "term_structure": self.volatility.term_structure_state,
            "skew": self.volatility.skew_state,
            "event": (
                {
                    "type": str(self.event.event_type),
                    "timestamp": self.event.event_timestamp.isoformat(),
                    "importance": round(self.event.importance, 3),
                }
                if self.event
                else None
            ),
            "chain_contracts": len(self.chain.contracts) if self.chain else 0,
            "expirations": [d.isoformat() for d in (self.chain.expirations if self.chain else [])],
            "drawdown": _r(self.portfolio.drawdown) if self.portfolio else None,
            "exposure_pct": _r(self.portfolio.exposure_pct) if self.portfolio else None,
        }


def _r(v: float | None, nd: int = 4) -> float | None:
    return None if v is None else round(v, nd)


__all__ = [
    "Bar",
    "EventData",
    "EventRegime",
    "EventType",
    "Greeks",
    "LiquidityMetrics",
    "MarketCondition",
    "MarketState",
    "OptionChain",
    "OptionContract",
    "OptionRight",
    "OrderSide",
    "PortfolioState",
    "PositionIntent",
    "Quote",
    "RegimeState",
    "TrendState",
    "VolatilityRegime",
    "VolatilityState",
]
