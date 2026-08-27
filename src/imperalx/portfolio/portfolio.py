"""Portfolio accounting.

Single source of truth for equity, cash, open positions and the exposure
figures the risk engine gates on.  The same class serves the backtester and the
live paper loop, which is deliberate: if research and production computed
exposure differently, the risk limits verified in backtest would not be the
limits enforced in production.

Two accounting choices worth stating:

**Exposure is the sum of ``max_loss``.**  Not notional, not premium.  For
defined-risk structures it is what the account can actually lose, which is the
number a limit should be expressed in.

**Equity is cash plus the mark of open positions.**  Marks come from live
quotes via :meth:`Position.mark_to_market`; a position that cannot be marked
raises rather than silently holding its last value.
"""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass, field
from datetime import UTC, date, datetime
from typing import Any

from imperalx.data.schemas import OptionChain, PortfolioState
from imperalx.errors import CalculationError
from imperalx.logging import get_logger
from imperalx.portfolio.positions import ExitReason, Position, PositionStatus

log = get_logger("portfolio")


@dataclass
class EquityPoint:
    timestamp: datetime
    equity: float
    cash: float
    open_positions: int
    gross_exposure: float
    realized_pnl: float
    unrealized_pnl: float
    drawdown: float


@dataclass
class Portfolio:
    """Cash, positions, and the equity curve."""

    initial_equity: float
    cash: float = 0.0
    positions: dict[str, Position] = field(default_factory=dict)
    closed: list[Position] = field(default_factory=list)
    equity_curve: list[EquityPoint] = field(default_factory=list)
    peak_equity: float = 0.0
    _day_start_equity: float = 0.0
    _current_day: date | None = None

    def __post_init__(self) -> None:
        if self.initial_equity <= 0:
            raise CalculationError("initial equity must be positive", equity=self.initial_equity)
        if self.cash == 0.0:
            self.cash = self.initial_equity
        self.peak_equity = max(self.peak_equity, self.initial_equity)
        self._day_start_equity = self.initial_equity

    # ---- valuation ------------------------------------------------------

    @property
    def open_positions(self) -> list[Position]:
        return [p for p in self.positions.values() if p.is_open]

    @property
    def market_value(self) -> float:
        """Mark value of every open position."""
        return sum(p.mark_value for p in self.open_positions)

    @property
    def equity(self) -> float:
        return self.cash + self.market_value

    @property
    def realized_pnl(self) -> float:
        return sum(p.realized_pnl or 0.0 for p in self.closed)

    @property
    def unrealized_pnl(self) -> float:
        return sum(p.unrealized_pnl for p in self.open_positions)

    @property
    def total_pnl(self) -> float:
        return self.equity - self.initial_equity

    @property
    def gross_exposure(self) -> float:
        """Sum of ``max_loss`` across open positions — what the limits measure."""
        return sum(p.max_loss for p in self.open_positions)

    @property
    def drawdown(self) -> float:
        peak = max(self.peak_equity, self.initial_equity)
        return max(0.0, (peak - self.equity) / peak) if peak > 0 else 0.0

    # ---- lifecycle ------------------------------------------------------

    def open_position(self, position: Position) -> Position:
        """Record a fill. Cash moves by the full cost including fees."""
        if position.position_id in self.positions:
            raise CalculationError("duplicate position id", position_id=position.position_id)
        self.cash -= position.entry_cost + position.entry_fees
        self.positions[position.position_id] = position
        log.info(
            "position opened",
            symbol=position.symbol,
            strategy=position.strategy,
            contracts=position.contracts,
            cost=round(position.entry_cost, 2),
            cash=round(self.cash, 2),
        )
        return position

    def close_position(
        self,
        position_id: str,
        exit_time: datetime,
        exit_value: float,
        fees: float,
        reason: ExitReason,
        underlying_price: float | None = None,
    ) -> Position:
        position = self.positions.get(position_id)
        if position is None:
            raise CalculationError("unknown position", position_id=position_id)
        position.close(exit_time, exit_value, fees, reason, underlying_price)
        self.cash += exit_value - fees
        self.closed.append(position)
        log.info(
            "position closed",
            symbol=position.symbol,
            strategy=position.strategy,
            pnl=round(position.pnl, 2),
            reason=str(reason),
            cash=round(self.cash, 2),
        )
        return position

    def mark_all(self, chains: dict[str, OptionChain], asof: datetime) -> list[str]:
        """Mark every open position. Returns the ids that could not be marked.

        Unmarkable positions are *reported*, not hidden: the caller decides
        whether to halt, and the audit log records that equity is incomplete.
        """
        failures: list[str] = []
        for position in self.open_positions:
            chain = chains.get(position.symbol)
            if chain is None:
                failures.append(position.position_id)
                continue
            try:
                position.mark_to_market(chain)
            except CalculationError as exc:
                failures.append(position.position_id)
                log.warning(
                    "could not mark position", position_id=position.position_id, error=str(exc)
                )
        self._record_equity(asof)
        return failures

    def _record_equity(self, asof: datetime) -> None:
        equity = self.equity
        self.peak_equity = max(self.peak_equity, equity)
        day = asof.date()
        if self._current_day != day:
            self._current_day = day
            self._day_start_equity = equity
        self.equity_curve.append(
            EquityPoint(
                timestamp=asof,
                equity=equity,
                cash=self.cash,
                open_positions=len(self.open_positions),
                gross_exposure=self.gross_exposure,
                realized_pnl=self.realized_pnl,
                unrealized_pnl=self.unrealized_pnl,
                drawdown=self.drawdown,
            )
        )

    def record_equity(self, asof: datetime) -> None:
        """Append an equity-curve point without re-marking."""
        self._record_equity(asof)

    # ---- risk-engine interface ------------------------------------------

    def state(self, asof: datetime | None = None) -> PortfolioState:
        """The immutable snapshot the risk engine consumes."""
        by_symbol: dict[str, int] = defaultdict(int)
        by_strategy: dict[str, int] = defaultdict(int)
        by_event: dict[str, int] = defaultdict(int)
        by_sector: dict[str, int] = defaultdict(int)

        for p in self.open_positions:
            by_symbol[p.symbol] += 1
            by_strategy[p.strategy] += 1
            by_sector[p.sector] += 1
            if p.event_key:
                by_event[p.event_key] += 1

        return PortfolioState(
            asof=asof or datetime.now(tz=UTC),
            equity=max(1e-6, self.equity),
            cash=self.cash,
            start_of_day_equity=self._day_start_equity,
            peak_equity=max(self.peak_equity, self.initial_equity),
            open_positions=len(self.open_positions),
            gross_exposure=self.gross_exposure,
            positions_by_symbol=dict(by_symbol),
            positions_by_strategy=dict(by_strategy),
            positions_by_event=dict(by_event),
            positions_by_sector=dict(by_sector),
            realized_pnl=self.realized_pnl,
            unrealized_pnl=self.unrealized_pnl,
        )

    # ---- reporting ------------------------------------------------------

    def summary(self) -> dict[str, Any]:
        closed = self.closed
        wins = [p for p in closed if (p.realized_pnl or 0) > 0]
        return {
            "initial_equity": round(self.initial_equity, 2),
            "equity": round(self.equity, 2),
            "cash": round(self.cash, 2),
            "total_pnl": round(self.total_pnl, 2),
            "total_return": round(self.total_pnl / self.initial_equity, 5),
            "realized_pnl": round(self.realized_pnl, 2),
            "unrealized_pnl": round(self.unrealized_pnl, 2),
            "open_positions": len(self.open_positions),
            "closed_positions": len(closed),
            "win_rate": round(len(wins) / len(closed), 4) if closed else None,
            "gross_exposure": round(self.gross_exposure, 2),
            "exposure_pct": round(self.gross_exposure / self.equity, 5) if self.equity > 0 else 0.0,
            "drawdown": round(self.drawdown, 5),
            "peak_equity": round(self.peak_equity, 2),
        }

    def positions_table(self) -> list[dict[str, Any]]:
        return [p.to_dict() for p in self.open_positions]

    def trade_history(self) -> list[dict[str, Any]]:
        return [p.to_dict() for p in self.closed]

    def has_position_in(self, symbol: str) -> bool:
        return any(p.symbol == symbol for p in self.open_positions)

    def expiring_on_or_before(self, asof: datetime) -> list[Position]:
        return [p for p in self.open_positions if p.expiration <= asof.date()]

    def by_status(self, status: PositionStatus) -> list[Position]:
        return [p for p in self.positions.values() if p.status is status]


__all__ = ["EquityPoint", "Portfolio"]
