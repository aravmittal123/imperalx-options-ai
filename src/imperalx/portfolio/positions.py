"""Open-position tracking.

A :class:`Position` is a candidate that actually got filled.  It keeps the
entry, the current mark, and the exit — which is what makes the difference
between *predicted* and *realised* measurable, and therefore what makes the
feedback layer meaningful rather than decorative.

Marking to market re-prices every leg from live quotes.  Marking on the entry
price and calling it unrealised P&L, which is what a naive implementation does,
would make every position look flat until it closed.
"""

from __future__ import annotations

import uuid
from dataclasses import dataclass, field
from datetime import date, datetime
from enum import StrEnum
from typing import Any

from imperalx.data.schemas import OptionChain, OptionContract, OrderSide, PositionIntent
from imperalx.errors import CalculationError
from imperalx.strategies.models import OptionLeg, StrategyCandidate


class PositionStatus(StrEnum):
    OPEN = "open"
    CLOSED = "closed"
    EXPIRED = "expired"


class ExitReason(StrEnum):
    PROFIT_TARGET = "profit_target"
    STOP_LOSS = "stop_loss"
    TIME_EXIT = "time_exit"
    EXPIRY = "expiry"
    RISK_HALT = "risk_halt"
    MANUAL = "manual"


@dataclass
class Position:
    """One filled structure and everything that happened to it."""

    position_id: str
    symbol: str
    strategy: str
    legs: tuple[OptionLeg, ...]
    contracts: int
    expiration: date

    entry_time: datetime
    entry_cost: float  # signed dollars: positive = debit paid
    entry_fees: float
    max_loss: float  # dollars, total across contracts
    max_profit: float
    break_evens: tuple[float, ...]

    underlying_entry: float
    regime_label: str = ""
    sector: str = "unknown"
    event_key: str | None = None

    predicted_move_pct: float | None = None
    predicted_iv: float | None = None
    strategy_score: float = 0.0
    confidence: float = 0.0
    expected_edge: float = 0.0
    candidate_id: str = ""

    status: PositionStatus = PositionStatus.OPEN
    mark_value: float = 0.0  # current market value of the structure
    exit_time: datetime | None = None
    exit_value: float | None = None
    exit_fees: float = 0.0
    exit_reason: ExitReason | None = None
    underlying_exit: float | None = None
    metadata: dict[str, Any] = field(default_factory=dict)

    # ---- construction ---------------------------------------------------

    @classmethod
    def from_candidate(
        cls,
        candidate: StrategyCandidate,
        entry_time: datetime,
        fill_cost: float,
        fees: float,
        sector: str = "unknown",
        event_key: str | None = None,
    ) -> Position:
        return cls(
            position_id=uuid.uuid4().hex[:12],
            symbol=candidate.symbol,
            strategy=candidate.strategy,
            legs=candidate.legs,
            contracts=candidate.contracts,
            expiration=candidate.expiration,
            entry_time=entry_time,
            entry_cost=fill_cost,
            entry_fees=fees,
            max_loss=candidate.max_loss * candidate.contracts,
            max_profit=(
                float("inf")
                if candidate.max_profit == float("inf")
                else candidate.max_profit * candidate.contracts
            ),
            break_evens=candidate.break_evens,
            underlying_entry=candidate.underlying_price,
            regime_label=candidate.regime_label,
            sector=sector,
            event_key=event_key,
            predicted_move_pct=candidate.expected_move_pct,
            predicted_iv=candidate.implied_volatility,
            strategy_score=candidate.score,
            confidence=candidate.confidence,
            expected_edge=candidate.expected_edge,
            candidate_id=candidate.candidate_id,
            mark_value=fill_cost,
        )

    # ---- valuation ------------------------------------------------------

    def mark_to_market(self, source: OptionChain | dict[str, OptionContract]) -> float:
        """Re-price every leg. Returns the structure's current market value.

        ``source`` is either a chain or an explicit ``{occ: contract}`` mapping
        (from :meth:`DataProvider.price_contracts`). The mapping form exists
        because a position's legs drift outside the current chain's strike band
        as the underlying moves.

        Raises when a leg cannot be priced rather than carrying the stale mark
        forward — a position whose value is unknown must be visibly unknown.
        """
        by_symbol = source if isinstance(source, dict) else {c.symbol: c for c in source.contracts}
        total = 0.0
        for leg in self.legs:
            contract = by_symbol.get(leg.symbol)
            if contract is None or contract.quote is None:
                raise CalculationError(
                    "cannot mark position: leg missing from chain",
                    position_id=self.position_id,
                    leg=leg.symbol,
                )
            # Exit price: we sell longs at the bid, buy back shorts at the ask.
            price = contract.quote.bid if leg.is_long else contract.quote.ask
            total += leg.signed_quantity * price * leg.multiplier
        self.mark_value = total * self.contracts
        return self.mark_value

    def value_at_expiry(self, underlying_price: float) -> float:
        """Structure value at expiration for a given settlement price."""
        return sum(leg.value_at_expiry(underlying_price) for leg in self.legs) * self.contracts

    # ---- P&L ------------------------------------------------------------

    @property
    def cost_basis(self) -> float:
        """Total dollars paid to open (debit positive, credit negative), plus fees."""
        return self.entry_cost + self.entry_fees

    @property
    def unrealized_pnl(self) -> float:
        if self.status is not PositionStatus.OPEN:
            return 0.0
        return self.mark_value - self.entry_cost - self.entry_fees

    @property
    def realized_pnl(self) -> float | None:
        if self.exit_value is None:
            return None
        return self.exit_value - self.entry_cost - self.entry_fees - self.exit_fees

    @property
    def pnl(self) -> float:
        realized = self.realized_pnl
        return realized if realized is not None else self.unrealized_pnl

    @property
    def return_on_risk(self) -> float | None:
        """P&L as a fraction of the maximum the position could have lost."""
        if self.max_loss <= 0:
            return None
        return self.pnl / self.max_loss

    @property
    def holding_days(self) -> float:
        end = self.exit_time or self.entry_time
        return (end - self.entry_time).total_seconds() / 86400.0

    @property
    def is_open(self) -> bool:
        return self.status is PositionStatus.OPEN

    def days_to_expiry(self, asof: datetime) -> int:
        return (self.expiration - asof.date()).days

    # ---- lifecycle ------------------------------------------------------

    def close(
        self,
        exit_time: datetime,
        exit_value: float,
        fees: float,
        reason: ExitReason,
        underlying_price: float | None = None,
    ) -> None:
        if self.status is not PositionStatus.OPEN:
            raise CalculationError("position is already closed", position_id=self.position_id)
        self.exit_time = exit_time
        self.exit_value = exit_value
        self.exit_fees = fees
        self.exit_reason = reason
        self.underlying_exit = underlying_price
        self.status = (
            PositionStatus.EXPIRED if reason is ExitReason.EXPIRY else PositionStatus.CLOSED
        )
        self.mark_value = exit_value

    def closing_legs(self) -> list[OptionLeg]:
        """The legs of the closing order — every leg with its side reversed."""
        out: list[OptionLeg] = []
        for leg in self.legs:
            side = OrderSide.SELL if leg.is_long else OrderSide.BUY
            out.append(
                OptionLeg(
                    symbol=leg.symbol,
                    underlying=leg.underlying,
                    expiration=leg.expiration,
                    strike=leg.strike,
                    right=leg.right,
                    side=side,
                    quantity=leg.quantity,
                    position_intent=(
                        PositionIntent.SELL_TO_CLOSE if leg.is_long else PositionIntent.BUY_TO_CLOSE
                    ),
                    multiplier=leg.multiplier,
                    entry_price=leg.entry_price,
                    mid_price=leg.mid_price,
                )
            )
        return out

    # ---- persistence ----------------------------------------------------
    #
    # `to_dict` is a *summary* for display; it deliberately drops the legs.
    # `to_state`/`from_state` are the round-trip pair, and they must stay exactly
    # that: a session that reloads a position with its legs subtly altered would
    # mark and close it against the wrong contracts.

    def to_state(self) -> dict[str, Any]:
        """Complete, JSON-safe state. Round-trips through :meth:`from_state`."""
        return {
            "position_id": self.position_id,
            "symbol": self.symbol,
            "strategy": self.strategy,
            # Only the declared fields. `model_dump` would also emit computed
            # fields (`signed_quantity`, `cash_flow`), which `extra="forbid"`
            # then rejects on the way back in.
            "legs": [
                leg.model_dump(mode="json", include=set(OptionLeg.model_fields))
                for leg in self.legs
            ],
            "contracts": self.contracts,
            "expiration": self.expiration.isoformat(),
            "entry_time": self.entry_time.isoformat(),
            "entry_cost": self.entry_cost,
            "entry_fees": self.entry_fees,
            "max_loss": self.max_loss,
            "max_profit": None if self.max_profit == float("inf") else self.max_profit,
            "break_evens": list(self.break_evens),
            "underlying_entry": self.underlying_entry,
            "regime_label": self.regime_label,
            "sector": self.sector,
            "event_key": self.event_key,
            "predicted_move_pct": self.predicted_move_pct,
            "predicted_iv": self.predicted_iv,
            "strategy_score": self.strategy_score,
            "confidence": self.confidence,
            "expected_edge": self.expected_edge,
            "candidate_id": self.candidate_id,
            "status": str(self.status),
            "mark_value": self.mark_value,
            "metadata": self.metadata,
        }

    @classmethod
    def from_state(cls, state: dict[str, Any]) -> Position:
        """Rebuild a position from :meth:`to_state`. Validates the legs."""
        legs = tuple(OptionLeg.model_validate(leg) for leg in state["legs"])
        max_profit = state.get("max_profit")
        return cls(
            position_id=state["position_id"],
            symbol=state["symbol"],
            strategy=state["strategy"],
            legs=legs,
            contracts=int(state["contracts"]),
            expiration=date.fromisoformat(state["expiration"]),
            entry_time=datetime.fromisoformat(state["entry_time"]),
            entry_cost=float(state["entry_cost"]),
            entry_fees=float(state["entry_fees"]),
            max_loss=float(state["max_loss"]),
            max_profit=float("inf") if max_profit is None else float(max_profit),
            break_evens=tuple(state.get("break_evens", ())),
            underlying_entry=float(state["underlying_entry"]),
            regime_label=state.get("regime_label", ""),
            sector=state.get("sector", "unknown"),
            event_key=state.get("event_key"),
            predicted_move_pct=state.get("predicted_move_pct"),
            predicted_iv=state.get("predicted_iv"),
            strategy_score=float(state.get("strategy_score", 0.0)),
            confidence=float(state.get("confidence", 0.0)),
            expected_edge=float(state.get("expected_edge", 0.0)),
            candidate_id=state.get("candidate_id", ""),
            status=PositionStatus(state.get("status", "open")),
            mark_value=float(state.get("mark_value", 0.0)),
            metadata=dict(state.get("metadata", {})),
        )

    # ---- reporting ------------------------------------------------------

    def to_dict(self) -> dict[str, Any]:
        return {
            "position_id": self.position_id,
            "symbol": self.symbol,
            "strategy": self.strategy,
            "contracts": self.contracts,
            "expiration": self.expiration.isoformat(),
            "status": str(self.status),
            "entry_time": self.entry_time.isoformat(),
            "entry_cost": round(self.entry_cost, 2),
            "exit_time": self.exit_time.isoformat() if self.exit_time else None,
            "exit_value": None if self.exit_value is None else round(self.exit_value, 2),
            "pnl": round(self.pnl, 2),
            "return_on_risk": None
            if self.return_on_risk is None
            else round(self.return_on_risk, 4),
            "max_loss": round(self.max_loss, 2),
            "exit_reason": str(self.exit_reason) if self.exit_reason else None,
            "regime_label": self.regime_label,
            "holding_days": round(self.holding_days, 2),
            "underlying_entry": round(self.underlying_entry, 2),
            "underlying_exit": None
            if self.underlying_exit is None
            else round(self.underlying_exit, 2),
            "strategy_score": self.strategy_score,
            "confidence": self.confidence,
        }


__all__ = ["ExitReason", "Position", "PositionStatus"]
