"""In-process paper simulator (spec §31).

Fills orders against the current option chain using the *same* cost model the
backtester and the live limit-price logic use
(:mod:`imperalx.options.quotes`).  That shared model is the point: if the
simulator were more optimistic than production, every CI test would pass on
assumptions production does not hold.

What it models: crossing part of the spread, per-contract commissions and
regulatory fees, limit prices that are not marketable, and rejections when a leg
has no quote.

What it does **not** model, and therefore what a green test here does not prove:
queue position, partial fills, latency, quote movement between decision and
fill, halts, or an exchange rejecting a spread it does not recognise.  Those are
listed here rather than in a footnote because a simulator's honest description
of its own limits is what stops it being mistaken for evidence.
"""

from __future__ import annotations

import uuid
from collections.abc import Iterable
from datetime import UTC, datetime
from typing import Any

from imperalx.config import AppConfig, Secrets
from imperalx.data.schemas import OptionChain, OptionContract, OrderSide
from imperalx.errors import ExecutionError, OrderRejectedError
from imperalx.execution.base import (
    AccountInfo,
    BrokerPosition,
    ExecutionProvider,
    ExecutionResult,
    OrderRequest,
    OrderStatus,
)
from imperalx.options.quotes import estimate_fill, fees_for


class PaperSimulatorExecutionProvider(ExecutionProvider):
    """Deterministic fills against a supplied chain. No network, no credentials."""

    name = "simulator"
    supports_multileg = True

    def __init__(
        self,
        config: AppConfig,
        secrets: Secrets | None = None,
        *,
        starting_equity: float | None = None,
    ) -> None:
        super().__init__(config, secrets)
        self.equity = starting_equity or config.backtest.initial_equity
        self.cash = self.equity
        self._chains: dict[str, OptionChain] = {}
        self._contracts: dict[str, OptionContract] = {}
        self._orders: dict[str, dict[str, Any]] = {}
        self._positions: dict[str, BrokerPosition] = {}
        self._client_ids: set[str] = set()
        self._now: datetime = datetime.now(tz=UTC)

    # ---- test/backtest control -------------------------------------------

    def set_chain(self, chain: OptionChain) -> None:
        """Supply the chain orders will fill against."""
        self._chains[chain.underlying] = chain
        self._contracts.update({c.symbol: c for c in chain.contracts})

    def set_contracts(self, contracts: Iterable[OptionContract]) -> None:
        """Register individual contracts the simulator can fill.

        A real broker can fill any listed contract. This simulator only knows
        what it has been handed, and a *closing* order routinely references
        strikes that have drifted outside the current chain's band — which is
        exactly when a position has moved and most needs to be closed. Callers
        managing positions over time register the legs here.
        """
        self._contracts.update({c.symbol: c for c in contracts})

    def set_clock(self, now: datetime) -> None:
        self._now = now

    def set_equity(self, equity: float, cash: float | None = None) -> None:
        self.equity = equity
        self.cash = cash if cash is not None else equity

    # ---- account ---------------------------------------------------------

    def get_account(self) -> AccountInfo:
        return AccountInfo(
            account_number="SIMULATOR",
            equity=self.equity,
            cash=self.cash,
            buying_power=self.cash,
            paper=True,
            options_trading_level=3,
            positions_count=len(self._positions),
            raw={"provider": "simulator"},
        )

    def get_positions(self) -> list[BrokerPosition]:
        return list(self._positions.values())

    def get_orders(self, status: str = "open") -> list[dict[str, Any]]:
        if status == "all":
            return list(self._orders.values())
        return [
            o
            for o in self._orders.values()
            if (o["status"] == OrderStatus.FILLED) == (status == "closed")
        ]

    def get_order(self, order_id: str) -> dict[str, Any]:
        order = self._orders.get(order_id)
        if order is None:
            raise ExecutionError("unknown order", order_id=order_id, provider=self.name)
        return order

    def cancel_order(self, order_id: str) -> bool:
        order = self.get_order(order_id)
        if OrderStatus(order["status"]).is_terminal:
            return False
        order["status"] = OrderStatus.CANCELLED
        return True

    # ---- submission ------------------------------------------------------

    def _submit(self, request: OrderRequest) -> ExecutionResult:
        # Idempotency: the same client order id never opens two positions.
        if request.client_order_id in self._client_ids:
            raise OrderRejectedError(
                "duplicate client order id; this order was already submitted",
                client_order_id=request.client_order_id,
                provider=self.name,
            )

        chain = self._chains.get(request.symbol)
        if chain is None and not self._contracts:
            raise OrderRejectedError(
                "simulator has no quotes for this symbol; call set_chain() or set_contracts()",
                symbol=request.symbol,
            )

        by_symbol = dict(self._contracts)
        if chain is not None:
            by_symbol.update({c.symbol: c for c in chain.contracts})
        fills: list[dict[str, Any]] = []
        net_price = 0.0

        for leg in request.legs:
            contract = by_symbol.get(leg.symbol)
            if contract is None:
                raise OrderRejectedError("leg not found in the chain", leg=leg.symbol)
            if contract.quote is None or not contract.quote.is_tradeable:
                raise OrderRejectedError("leg has no two-sided quote", leg=leg.symbol)

            fill = estimate_fill(contract.quote, leg.side, self.config.costs)
            sign = 1.0 if leg.side is OrderSide.BUY else -1.0
            net_price += sign * fill.price * leg.quantity
            fills.append(
                {
                    "symbol": leg.symbol,
                    "side": str(leg.side),
                    "ratio_qty": leg.quantity,
                    "fill_price": round(fill.price, 4),
                    "mid": round(fill.reference_mid, 4),
                    "slippage": round(fill.slippage, 4),
                }
            )

        # Limit-price check on the *net* structure price.
        if request.limit_price is not None and not self._marketable(net_price, request.limit_price):
            order_id = uuid.uuid4().hex[:16]
            self._orders[order_id] = {
                "order_id": order_id,
                "client_order_id": request.client_order_id,
                "status": OrderStatus.ACCEPTED,
                "request": request.to_dict(),
                "net_price": round(net_price, 4),
                "submitted_at": self._now.isoformat(),
            }
            self.log.info(
                "order accepted but not marketable at the limit",
                net=round(net_price, 4),
                limit=request.limit_price,
            )
            return ExecutionResult(
                accepted=True,
                status=OrderStatus.ACCEPTED,
                order_id=order_id,
                client_order_id=request.client_order_id,
                provider=self.name,
                submitted_at=self._now,
                message=f"resting: net {net_price:+.2f} is outside the limit {request.limit_price:+.2f}",
            )

        multiplier = request.legs[0].multiplier if request.legs else 100
        contracts_total = request.quantity * len(request.legs)
        fees = fees_for(contracts_total, self.config.costs)
        cash_delta = -(net_price * request.quantity * multiplier) - fees
        self.cash += cash_delta

        order_id = uuid.uuid4().hex[:16]
        self._client_ids.add(request.client_order_id)
        self._orders[order_id] = {
            "order_id": order_id,
            "client_order_id": request.client_order_id,
            "status": OrderStatus.FILLED,
            "request": request.to_dict(),
            "net_price": round(net_price, 4),
            "fees": round(fees, 4),
            "filled_at": self._now.isoformat(),
            "legs": fills,
        }
        for leg, filled in zip(request.legs, fills, strict=True):
            signed = leg.signed_quantity * request.quantity
            existing = self._positions.get(leg.symbol)
            qty = (existing.quantity if existing else 0) + signed
            if qty == 0:
                self._positions.pop(leg.symbol, None)
                continue
            fill_price = float(filled["fill_price"])
            self._positions[leg.symbol] = BrokerPosition(
                symbol=leg.symbol,
                quantity=qty,
                average_entry_price=fill_price,
                market_value=qty * fill_price * multiplier,
                unrealized_pnl=0.0,
            )

        self.log.info(
            "order filled",
            symbol=request.symbol,
            quantity=request.quantity,
            net_price=round(net_price, 4),
            fees=round(fees, 2),
        )
        return ExecutionResult(
            accepted=True,
            status=OrderStatus.FILLED,
            order_id=order_id,
            client_order_id=request.client_order_id,
            filled_quantity=request.quantity,
            filled_avg_price=round(net_price, 4),
            submitted_at=self._now,
            filled_at=self._now,
            provider=self.name,
            legs_filled=tuple(fills),
            raw={"fees": fees, "cash_delta": cash_delta},
        )

    @staticmethod
    def _marketable(net_price: float, limit_price: float) -> bool:
        """Would this fill at the limit?

        Debit (net > 0): fills if the market price is at or below the limit.
        Credit (net < 0): fills if the credit received is at least the limit.
        """
        if net_price >= 0:
            return net_price <= limit_price + 1e-9
        return net_price <= limit_price + 1e-9

    # ---- reset -----------------------------------------------------------

    def reset(self) -> None:
        self._orders.clear()
        self._contracts.clear()
        self._positions.clear()
        self._client_ids.clear()
        self.cash = self.equity

    def health_check(self) -> dict[str, Any]:
        return {
            "provider": self.name,
            "status": "ok",
            "paper": True,
            "equity": round(self.equity, 2),
            "cash": round(self.cash, 2),
            "chains_loaded": sorted(self._chains),
            "orders": len(self._orders),
            "note": "simulated fills; no queue position, latency or partial fills modelled",
        }


__all__ = ["PaperSimulatorExecutionProvider"]
