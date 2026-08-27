"""Alpaca REST execution provider (spec §26).

The default production path.  Submits multi-leg options orders with
``order_class="mleg"``, which Alpaca supports for up to four legs.

Order lifecycle is handled properly rather than fire-and-forget: an order is
submitted, then polled until it reaches a terminal state or the poll timeout
expires.  A timeout is reported as a timeout, not as a failure — the order may
still be working at the broker, and treating "I don't know" as "it didn't
happen" is how you end up with two positions.  The deterministic
``client_order_id`` (see :mod:`imperalx.execution.order_builder`) is what makes
a retry safe in that situation.
"""

from __future__ import annotations

import time
from typing import Any

from imperalx.config import AppConfig, Secrets
from imperalx.errors import (
    ConfigurationError,
    DuplicateOrderError,
    ExecutionError,
    OrderRejectedError,
    OrderTimeoutError,
    ProviderAuthError,
    ProviderRateLimitError,
    ProviderTimeoutError,
)
from imperalx.execution.base import (
    AccountInfo,
    BrokerPosition,
    ExecutionProvider,
    ExecutionResult,
    OrderRequest,
    OrderStatus,
    utcnow,
)

_STATUS_MAP = {
    "new": OrderStatus.ACCEPTED,
    "accepted": OrderStatus.ACCEPTED,
    "pending_new": OrderStatus.PENDING,
    "accepted_for_bidding": OrderStatus.ACCEPTED,
    "partially_filled": OrderStatus.PARTIALLY_FILLED,
    "filled": OrderStatus.FILLED,
    "done_for_day": OrderStatus.EXPIRED,
    "canceled": OrderStatus.CANCELLED,
    "cancelled": OrderStatus.CANCELLED,
    "expired": OrderStatus.EXPIRED,
    "rejected": OrderStatus.REJECTED,
    "suspended": OrderStatus.PENDING,
    "pending_cancel": OrderStatus.PENDING,
    "replaced": OrderStatus.CANCELLED,
}


class AlpacaAPIExecutionProvider(ExecutionProvider):
    """Execution through ``alpaca-py``'s ``TradingClient``, paper endpoint only."""

    name = "alpaca_api"
    supports_multileg = True

    def __init__(self, config: AppConfig, secrets: Secrets | None = None) -> None:
        super().__init__(config, secrets)
        if not self.secrets.has_alpaca:
            raise ProviderAuthError("ALPACA_API_KEY and ALPACA_SECRET_KEY are required")
        try:
            from alpaca.trading.client import TradingClient
        except ImportError as exc:  # pragma: no cover - optional dependency
            raise ConfigurationError(
                "alpaca-py is not installed. Install with: pip install 'imperalx[alpaca]'"
            ) from exc

        # `paper=True` is hard-coded, not read from config. There is no code path
        # in this repository that constructs a live trading client.
        self._client = TradingClient(
            self.secrets.alpaca_api_key, self.secrets.alpaca_secret_key, paper=True
        )
        self.log.info("alpaca execution provider ready", paper=True)

    # ---- error mapping ----------------------------------------------------

    def _call(self, what: str, fn: Any, **ctx: Any) -> Any:
        try:
            return fn()
        except Exception as exc:  # noqa: BLE001 - translated, never swallowed
            text = f"{type(exc).__name__}: {exc}".lower()
            status = getattr(exc, "status_code", None) or getattr(exc, "code", None)
            if status in (401, 403) or "unauthor" in text or "forbidden" in text:
                raise ProviderAuthError(f"alpaca auth failed during {what}", **ctx) from exc
            if status == 429 or "rate limit" in text:
                raise ProviderRateLimitError(f"alpaca rate limit during {what}", **ctx) from exc
            if "timeout" in text or "timed out" in text:
                raise ProviderTimeoutError(f"alpaca timeout during {what}", **ctx) from exc
            if "duplicate" in text or "client_order_id" in text:
                raise DuplicateOrderError(
                    f"alpaca reports a duplicate order during {what}", **ctx
                ) from exc
            if "insufficient" in text or "rejected" in text or "not permitted" in text:
                raise OrderRejectedError(f"alpaca rejected the request: {exc}", **ctx) from exc
            raise ExecutionError(f"alpaca call failed during {what}: {exc}", **ctx) from exc

    # ---- account ----------------------------------------------------------

    def get_account(self) -> AccountInfo:
        account = self._call("get_account", lambda: self._client.get_account())
        raw = _as_dict(account)
        return AccountInfo(
            account_number=str(getattr(account, "account_number", "")),
            equity=float(getattr(account, "equity", 0) or 0),
            cash=float(getattr(account, "cash", 0) or 0),
            buying_power=float(getattr(account, "buying_power", 0) or 0),
            paper=True,
            options_trading_level=_int_or_none(getattr(account, "options_trading_level", None)),
            positions_count=len(self.get_positions()),
            raw=raw,
        )

    def get_positions(self) -> list[BrokerPosition]:
        positions = self._call("get_all_positions", lambda: self._client.get_all_positions())
        out: list[BrokerPosition] = []
        for p in positions or []:
            out.append(
                BrokerPosition(
                    symbol=str(p.symbol),
                    quantity=int(float(p.qty)),
                    average_entry_price=float(p.avg_entry_price or 0),
                    market_value=float(p.market_value or 0),
                    unrealized_pnl=float(p.unrealized_pl or 0),
                    raw=_as_dict(p),
                )
            )
        return out

    def get_orders(self, status: str = "open") -> list[dict[str, Any]]:
        from alpaca.trading.requests import GetOrdersRequest

        req = GetOrdersRequest(status=status, limit=200)
        orders = self._call("get_orders", lambda: self._client.get_orders(req), status=status)
        return [_as_dict(o) for o in (orders or [])]

    def get_order(self, order_id: str) -> dict[str, Any]:
        order = self._call(
            "get_order_by_id", lambda: self._client.get_order_by_id(order_id), order_id=order_id
        )
        return _as_dict(order)

    def cancel_order(self, order_id: str) -> bool:
        self._call(
            "cancel_order_by_id",
            lambda: self._client.cancel_order_by_id(order_id),
            order_id=order_id,
        )
        return True

    # ---- submission -------------------------------------------------------

    def _submit(self, request: OrderRequest) -> ExecutionResult:
        from alpaca.trading.enums import (
            OrderClass,
            OrderType,
            TimeInForce,
        )
        from alpaca.trading.enums import (
            OrderSide as AlpacaSide,
        )
        from alpaca.trading.enums import (
            PositionIntent as AlpacaIntent,
        )
        from alpaca.trading.requests import (
            LimitOrderRequest,
            MarketOrderRequest,
            OptionLegRequest,
        )

        legs = [
            OptionLegRequest(
                symbol=leg.symbol,
                side=AlpacaSide.BUY if leg.side.value == "buy" else AlpacaSide.SELL,
                ratio_qty=leg.quantity,
                position_intent=AlpacaIntent(leg.position_intent.value),
            )
            for leg in request.legs
        ]

        common: dict[str, Any] = {
            "qty": request.quantity,
            "order_class": OrderClass.MLEG if len(legs) > 1 else OrderClass.SIMPLE,
            "time_in_force": TimeInForce(request.time_in_force),
            "client_order_id": request.client_order_id,
            "legs": legs,
        }
        if len(legs) == 1:
            # A single-leg order does not use the legs array.
            leg = request.legs[0]
            common.pop("legs")
            common["symbol"] = leg.symbol
            common["side"] = AlpacaSide.BUY if leg.side.value == "buy" else AlpacaSide.SELL
            common["position_intent"] = AlpacaIntent(leg.position_intent.value)

        if request.order_type == "limit":
            if request.limit_price is None:
                raise ExecutionError("limit order requires a limit price")
            order_request = LimitOrderRequest(
                limit_price=round(request.limit_price, 2), type=OrderType.LIMIT, **common
            )
        else:
            order_request = MarketOrderRequest(type=OrderType.MARKET, **common)

        submitted = self._call(
            "submit_order",
            lambda: self._client.submit_order(order_request),
            symbol=request.symbol,
            client_order_id=request.client_order_id,
        )
        order_id = str(getattr(submitted, "id", "") or "")
        self.log.info("order submitted", order_id=order_id, symbol=request.symbol)

        return self._poll_until_terminal(order_id, request)

    def _poll_until_terminal(self, order_id: str, request: OrderRequest) -> ExecutionResult:
        """Poll until the order settles, or report a timeout honestly."""
        cfg = self.config.execution
        deadline = time.monotonic() + cfg.poll_timeout_seconds
        last: dict[str, Any] = {}

        while time.monotonic() < deadline:
            last = self.get_order(order_id)
            status = _map_status(last.get("status"))
            if status.is_terminal:
                filled = int(float(last.get("filled_qty") or 0))
                avg = last.get("filled_avg_price")
                if status is OrderStatus.REJECTED:
                    raise OrderRejectedError(
                        "broker rejected the order",
                        order_id=order_id,
                        reason=last.get("status"),
                        symbol=request.symbol,
                    )
                return ExecutionResult(
                    accepted=True,
                    status=status,
                    order_id=order_id,
                    client_order_id=request.client_order_id,
                    filled_quantity=filled,
                    filled_avg_price=float(avg) if avg else None,
                    submitted_at=utcnow(),
                    filled_at=utcnow() if status.is_success else None,
                    provider=self.name,
                    raw=last,
                    message=f"order reached terminal status {status}",
                )
            time.sleep(cfg.poll_interval_seconds)

        raise OrderTimeoutError(
            "order did not reach a terminal state within the poll timeout; "
            "it may still be working at the broker — check before resubmitting",
            order_id=order_id,
            client_order_id=request.client_order_id,
            last_status=last.get("status"),
            timeout_seconds=cfg.poll_timeout_seconds,
        )

    # ---- diagnostics ------------------------------------------------------

    def health_check(self) -> dict[str, Any]:
        base = super().health_check()
        if base.get("status") != "ok":
            return base
        account = self.get_account()
        level = account.options_trading_level
        base["options_capability"] = (
            "not enabled"
            if not level
            else f"level {level} ({'multi-leg supported' if level >= 3 else 'long options only'})"
        )
        base["multileg_ready"] = bool(level and level >= 3)
        return base


def _map_status(raw: Any) -> OrderStatus:
    if raw is None:
        return OrderStatus.PENDING
    return _STATUS_MAP.get(str(raw).lower().replace("orderstatus.", ""), OrderStatus.PENDING)


def _as_dict(obj: Any) -> dict[str, Any]:
    if isinstance(obj, dict):
        return obj
    for attr in ("model_dump", "dict", "_raw"):
        method = getattr(obj, attr, None)
        if callable(method):
            try:
                result = method()
                if isinstance(result, dict):
                    return {k: _jsonable(v) for k, v in result.items()}
            except (TypeError, ValueError):
                continue
        elif isinstance(method, dict):
            return method
    return {k: _jsonable(v) for k, v in vars(obj).items()} if hasattr(obj, "__dict__") else {}


def _jsonable(value: Any) -> Any:
    if isinstance(value, (str, int, float, bool, type(None))):
        return value
    return str(value)


def _int_or_none(value: Any) -> int | None:
    try:
        return int(value) if value is not None else None
    except (TypeError, ValueError):
        return None


__all__ = ["AlpacaAPIExecutionProvider"]
