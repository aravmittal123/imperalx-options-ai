"""The execution-provider contract (spec §25).

Four implementations sit behind this interface — Alpaca's REST API, its MCP
server, its CLI, and an in-process simulator — and the rest of ImperalX cannot
tell them apart.  That is what makes it possible to test the whole system
without credentials, and to switch execution paths from a config file.

Two invariants every provider must uphold, both enforced in this base class
rather than left to each implementation:

**Paper only.**  :func:`~imperalx.config.enforce_paper_mode` runs in
:meth:`__init__`. A provider cannot be constructed in a non-paper configuration.

**Risk approval is required.**  :meth:`submit_order` is a ``final`` template
method that calls :func:`~imperalx.risk.veto.assert_approved` before delegating
to ``_submit``. A subclass implements ``_submit`` and therefore *cannot* skip
the check — the only way to reach the broker is through a path that has already
verified an approval.
"""

from __future__ import annotations

import uuid
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from datetime import UTC, datetime
from enum import StrEnum
from typing import Any

from imperalx.config import AppConfig, Secrets, enforce_paper_mode
from imperalx.errors import ExecutionError
from imperalx.logging import get_logger
from imperalx.risk.veto import RiskDecision, assert_approved
from imperalx.strategies.models import OptionLeg, StrategyCandidate

log = get_logger("execution")


class OrderStatus(StrEnum):
    PENDING = "pending"
    ACCEPTED = "accepted"
    PARTIALLY_FILLED = "partially_filled"
    FILLED = "filled"
    CANCELLED = "cancelled"
    REJECTED = "rejected"
    EXPIRED = "expired"

    @property
    def is_terminal(self) -> bool:
        return self in (
            OrderStatus.FILLED,
            OrderStatus.CANCELLED,
            OrderStatus.REJECTED,
            OrderStatus.EXPIRED,
        )

    @property
    def is_success(self) -> bool:
        return self is OrderStatus.FILLED


@dataclass(frozen=True, slots=True)
class AccountInfo:
    account_number: str
    equity: float
    cash: float
    buying_power: float
    paper: bool
    options_trading_level: int | None = None
    positions_count: int = 0
    raw: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True, slots=True)
class OrderRequest:
    """A multi-leg order, ready to submit.

    ``client_order_id`` is generated deterministically from the candidate so a
    retry after a timeout cannot double-submit — see :meth:`build_order`.
    """

    symbol: str
    legs: tuple[OptionLeg, ...]
    quantity: int
    order_type: str
    limit_price: float | None
    time_in_force: str
    client_order_id: str
    order_class: str = "mleg"
    strategy: str = ""
    candidate_id: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "symbol": self.symbol,
            "order_class": self.order_class,
            "quantity": self.quantity,
            "order_type": self.order_type,
            "limit_price": self.limit_price,
            "time_in_force": self.time_in_force,
            "client_order_id": self.client_order_id,
            "strategy": self.strategy,
            "legs": [
                {
                    "symbol": leg.symbol,
                    "side": str(leg.side),
                    "ratio_qty": leg.quantity,
                    "position_intent": str(leg.position_intent),
                }
                for leg in self.legs
            ],
        }


@dataclass(frozen=True, slots=True)
class ExecutionResult:
    """What actually happened when an order was submitted."""

    accepted: bool
    status: OrderStatus
    order_id: str | None
    client_order_id: str
    filled_quantity: int = 0
    filled_avg_price: float | None = None
    submitted_at: datetime | None = None
    filled_at: datetime | None = None
    provider: str = ""
    message: str = ""
    legs_filled: tuple[dict[str, Any], ...] = ()
    raw: dict[str, Any] = field(default_factory=dict)

    @property
    def is_filled(self) -> bool:
        return self.status.is_success and self.filled_quantity > 0

    def to_audit(self) -> dict[str, Any]:
        return {
            "accepted": self.accepted,
            "status": str(self.status),
            "order_id": self.order_id,
            "client_order_id": self.client_order_id,
            "filled_quantity": self.filled_quantity,
            "filled_avg_price": self.filled_avg_price,
            "provider": self.provider,
            "message": self.message,
        }


@dataclass(frozen=True, slots=True)
class BrokerPosition:
    """A position as the *broker* sees it — used for reconciliation."""

    symbol: str
    quantity: int
    average_entry_price: float
    market_value: float
    unrealized_pnl: float
    raw: dict[str, Any] = field(default_factory=dict)


class ExecutionProvider(ABC):
    """Base class for every execution path."""

    name: str = "abstract"
    supports_multileg: bool = True

    def __init__(self, config: AppConfig, secrets: Secrets | None = None) -> None:
        self.config = config
        self.secrets = secrets or Secrets()
        # Non-negotiable: no provider exists outside paper/backtest mode.
        enforce_paper_mode(config, self.secrets)
        self.log = get_logger(f"execution.{self.name}")

    # ---- required interface ----------------------------------------------

    @abstractmethod
    def get_account(self) -> AccountInfo: ...

    @abstractmethod
    def get_positions(self) -> list[BrokerPosition]: ...

    @abstractmethod
    def get_orders(self, status: str = "open") -> list[dict[str, Any]]: ...

    @abstractmethod
    def get_order(self, order_id: str) -> dict[str, Any]: ...

    @abstractmethod
    def cancel_order(self, order_id: str) -> bool: ...

    @abstractmethod
    def _submit(self, request: OrderRequest) -> ExecutionResult:
        """Provider-specific submission. Never call this directly."""

    # ---- the gated submission path ---------------------------------------

    def submit_order(
        self, request: OrderRequest, risk_decision: RiskDecision | None
    ) -> ExecutionResult:
        """Submit an order. **The only sanctioned path to the broker.**

        Verifies the risk approval, checks the size against what risk
        authorised, and only then delegates.  Subclasses override ``_submit``,
        never this method.
        """
        decision = assert_approved(risk_decision, context=f"{self.name}.submit_order")

        if request.quantity > decision.max_position_size:
            raise ExecutionError(
                "order quantity exceeds the size the risk engine authorised",
                requested=request.quantity,
                authorised=decision.max_position_size,
                strategy=decision.strategy,
            )
        if self.config.execution.dry_run:
            self.log.warning("dry run: order not submitted", **request.to_dict())
            return ExecutionResult(
                accepted=False,
                status=OrderStatus.CANCELLED,
                order_id=None,
                client_order_id=request.client_order_id,
                provider=self.name,
                message="dry_run enabled; order was not submitted",
            )

        self.log.info(
            "submitting order",
            symbol=request.symbol,
            strategy=request.strategy,
            quantity=request.quantity,
            legs=len(request.legs),
            limit=request.limit_price,
            client_order_id=request.client_order_id,
        )
        return self._submit(request)

    # ---- shared helpers ---------------------------------------------------

    def build_order(self, candidate: StrategyCandidate, decision: RiskDecision) -> OrderRequest:
        from imperalx.execution.order_builder import build_order

        return build_order(candidate, decision, self.config)

    @staticmethod
    def new_client_order_id(prefix: str = "ipx") -> str:
        return f"{prefix}-{uuid.uuid4().hex[:16]}"

    def health_check(self) -> dict[str, Any]:
        try:
            account = self.get_account()
        except ExecutionError as exc:
            return {"provider": self.name, "status": "error", "error": str(exc)}
        return {
            "provider": self.name,
            "status": "ok",
            "paper": account.paper,
            "equity": account.equity,
            "buying_power": account.buying_power,
            "options_trading_level": account.options_trading_level,
            "open_positions": account.positions_count,
        }

    def close(self) -> None:
        return None

    def __enter__(self) -> ExecutionProvider:
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()

    def __repr__(self) -> str:  # pragma: no cover
        return f"<{type(self).__name__} name={self.name!r}>"


def utcnow() -> datetime:
    return datetime.now(tz=UTC)


def build_provider(
    config: AppConfig, secrets: Secrets | None = None, **kwargs: Any
) -> ExecutionProvider:
    """Factory keyed off ``execution.provider``. Imports are deferred so a
    missing optional dependency only breaks the path that needs it."""
    kind = config.execution.provider

    if kind == "simulator":
        from imperalx.execution.simulator import PaperSimulatorExecutionProvider

        return PaperSimulatorExecutionProvider(config, secrets, **kwargs)
    if kind == "alpaca_api":
        from imperalx.execution.alpaca_api import AlpacaAPIExecutionProvider

        return AlpacaAPIExecutionProvider(config, secrets)
    if kind == "alpaca_mcp":
        from imperalx.execution.alpaca_mcp import AlpacaMCPExecutionProvider

        return AlpacaMCPExecutionProvider(config, secrets)
    if kind == "alpaca_cli":
        from imperalx.execution.alpaca_cli import AlpacaCLIExecutionProvider

        return AlpacaCLIExecutionProvider(config, secrets)

    raise ExecutionError(f"unknown execution provider '{kind}'", provider=kind)


__all__ = [
    "AccountInfo",
    "BrokerPosition",
    "ExecutionProvider",
    "ExecutionResult",
    "OrderRequest",
    "OrderStatus",
    "build_provider",
    "utcnow",
]
