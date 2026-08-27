"""Position reconciliation.

Local state and broker state drift.  An order fills after a timeout was
reported, a position is closed manually in the Alpaca web UI, a leg is assigned
early, the process restarts mid-trade.  Every one of those leaves ImperalX
believing something false about its own exposure — and the risk engine sizes
from that belief, so a stale portfolio is not a cosmetic problem.

Policy: **the broker is the source of truth, and a disagreement is surfaced
rather than auto-corrected.**  Silently rewriting local state to match would
hide the bug that caused the drift.  :func:`reconcile` reports; a human, or an
explicit ``--fix`` flag, decides.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from imperalx.errors import ReconciliationError
from imperalx.execution.base import BrokerPosition, ExecutionProvider
from imperalx.logging import get_logger
from imperalx.portfolio.portfolio import Portfolio

log = get_logger("execution.reconciliation")


@dataclass(frozen=True, slots=True)
class Discrepancy:
    kind: str  # missing_locally | missing_at_broker | quantity_mismatch
    symbol: str
    local_quantity: int
    broker_quantity: int
    detail: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "kind": self.kind,
            "symbol": self.symbol,
            "local_quantity": self.local_quantity,
            "broker_quantity": self.broker_quantity,
            "detail": self.detail,
        }


@dataclass
class ReconciliationReport:
    broker_positions: int
    local_positions: int
    discrepancies: list[Discrepancy] = field(default_factory=list)
    open_orders: int = 0

    @property
    def is_clean(self) -> bool:
        return not self.discrepancies

    def to_dict(self) -> dict[str, Any]:
        return {
            "clean": self.is_clean,
            "broker_positions": self.broker_positions,
            "local_positions": self.local_positions,
            "open_orders": self.open_orders,
            "discrepancies": [d.to_dict() for d in self.discrepancies],
        }

    def explain(self) -> str:
        if self.is_clean:
            return (
                f"Reconciled: {self.broker_positions} broker leg(s) match "
                f"{self.local_positions} local position(s)."
            )
        lines = [f"{len(self.discrepancies)} discrepancy(ies) found:"]
        for d in self.discrepancies:
            lines.append(
                f"  - [{d.kind}] {d.symbol}: local {d.local_quantity}, broker {d.broker_quantity}. {d.detail}"
            )
        lines.append("The broker is authoritative. Investigate before trading further.")
        return "\n".join(lines)


def reconcile(portfolio: Portfolio, provider: ExecutionProvider) -> ReconciliationReport:
    """Compare local position legs against the broker's.

    Compares at the *leg* level (individual OCC symbols), because that is the
    granularity the broker reports and the level at which early assignment
    shows up.
    """
    broker: list[BrokerPosition] = provider.get_positions()
    broker_by_symbol = {p.symbol: p for p in broker}

    local_legs: dict[str, int] = {}
    for position in portfolio.open_positions:
        for leg in position.legs:
            local_legs[leg.symbol] = (
                local_legs.get(leg.symbol, 0) + leg.signed_quantity * position.contracts
            )

    discrepancies: list[Discrepancy] = []

    for symbol, local_qty in local_legs.items():
        broker_position = broker_by_symbol.get(symbol)
        broker_qty = broker_position.quantity if broker_position else 0
        if broker_qty != local_qty:
            discrepancies.append(
                Discrepancy(
                    kind="missing_at_broker" if broker_qty == 0 else "quantity_mismatch",
                    symbol=symbol,
                    local_quantity=local_qty,
                    broker_quantity=broker_qty,
                    detail=(
                        "we believe we hold this leg but the broker does not — an exit may "
                        "have filled, or a short leg may have been assigned"
                        if broker_qty == 0
                        else "quantities disagree; a partial fill or a manual adjustment is likely"
                    ),
                )
            )

    for symbol, broker_position in broker_by_symbol.items():
        if symbol not in local_legs and broker_position.quantity != 0:
            discrepancies.append(
                Discrepancy(
                    kind="missing_locally",
                    symbol=symbol,
                    local_quantity=0,
                    broker_quantity=broker_position.quantity,
                    detail="the broker holds a position ImperalX has no record of — "
                    "an order may have filled after a reported timeout",
                )
            )

    try:
        open_orders = len(provider.get_orders("open"))
    except Exception as exc:  # noqa: BLE001 - reported, not fatal to reconciliation
        log.warning("could not list open orders", error=str(exc))
        open_orders = -1

    report = ReconciliationReport(
        broker_positions=len(broker),
        local_positions=len(portfolio.open_positions),
        discrepancies=discrepancies,
        open_orders=open_orders,
    )
    if report.is_clean:
        log.info("reconciliation clean", broker=len(broker), local=len(portfolio.open_positions))
    else:
        log.warning("reconciliation found discrepancies", count=len(discrepancies))
    return report


def assert_clean(report: ReconciliationReport) -> None:
    """Raise unless local and broker state agree. Called before a paper session
    starts trading, so a session never begins from a state it misunderstands."""
    if not report.is_clean:
        raise ReconciliationError(
            "local and broker position state disagree; refusing to trade",
            discrepancies=[d.to_dict() for d in report.discrepancies],
        )


__all__ = ["Discrepancy", "ReconciliationReport", "assert_clean", "reconcile"]
