"""Alpaca MCP execution provider (spec §27).

Talks to the official Alpaca MCP server over stdio using the Model Context
Protocol.  Present as a third execution path so the architecture's claim — that
API, MCP and CLI are interchangeable behind one interface — is demonstrated
rather than asserted.

**Toolsets are minimal and explicit.**  The MCP server can expose account,
trading, options-data, stock-data, assets, news and more.  This provider
requests only what the configuration names, and the default list in
``configs/default.yaml`` is deliberately short.  Granting an agent-facing tool
surface wider than the task needs is how an autonomous system acquires
capabilities nobody decided to give it.

**Credentials come from the environment, never from Git.**  The server is
launched as a subprocess with the paper endpoint pinned, exactly as in
:mod:`imperalx.execution.alpaca_cli`.

The MCP client dependency is optional and imported lazily: nothing here is
needed to run the quant core, the backtester or the tests.
"""

from __future__ import annotations

import asyncio
import json
import os
from contextlib import asynccontextmanager
from typing import Any

from imperalx.config import AppConfig, Secrets
from imperalx.errors import (
    ConfigurationError,
    ExecutionError,
    MalformedResponseError,
    OrderRejectedError,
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

#: Toolsets requested from the MCP server. Keep this list as short as the task allows.
DEFAULT_TOOLSETS = ("account", "trading", "assets", "options-data", "stock-data", "news")

DEFAULT_TIMEOUT_SECONDS = 60


class AlpacaMCPExecutionProvider(ExecutionProvider):
    """Execution through the Alpaca MCP server.

    Each call opens a short-lived stdio session rather than holding one open.
    That costs a little latency and buys a great deal of robustness: a crashed
    or wedged server affects one call instead of the whole session, and there is
    no long-lived subprocess to leak.
    """

    name = "alpaca_mcp"
    supports_multileg = True

    def __init__(
        self,
        config: AppConfig,
        secrets: Secrets | None = None,
        *,
        toolsets: tuple[str, ...] = DEFAULT_TOOLSETS,
    ) -> None:
        super().__init__(config, secrets)
        if not self.secrets.has_alpaca:
            raise ConfigurationError("ALPACA_API_KEY and ALPACA_SECRET_KEY are required for MCP")
        self.command = self.secrets.alpaca_mcp_command
        self.toolsets = toolsets
        self._tool_cache: list[str] | None = None
        self.log.info(
            "alpaca MCP provider configured", command=self.command, toolsets=list(toolsets)
        )

    # ---- MCP plumbing -----------------------------------------------------

    @asynccontextmanager
    async def _session(self) -> Any:
        try:
            from mcp import ClientSession, StdioServerParameters
            from mcp.client.stdio import stdio_client
        except ImportError as exc:  # pragma: no cover - optional dependency
            raise ConfigurationError(
                "the 'mcp' package is not installed. Install with: pip install mcp. "
                "See docs/mcp_setup.md."
            ) from exc

        params = StdioServerParameters(
            command=self.command.split()[0],
            args=[*self.command.split()[1:], "--toolsets", ",".join(self.toolsets)],
            env=self._env(),
        )
        async with (
            stdio_client(params) as (read, write),
            ClientSession(read, write) as session,
        ):
            await session.initialize()
            yield session

    def _env(self) -> dict[str, str]:
        env = dict(os.environ)
        env["ALPACA_API_KEY"] = self.secrets.alpaca_api_key or ""
        env["ALPACA_SECRET_KEY"] = self.secrets.alpaca_secret_key or ""
        env["ALPACA_PAPER_TRADE"] = "True"
        env["APCA_API_BASE_URL"] = "https://paper-api.alpaca.markets"
        return env

    def _call_tool(self, tool: str, arguments: dict[str, Any] | None = None) -> Any:
        """Invoke one MCP tool synchronously, mapping failures to structured errors."""

        async def _inner() -> Any:
            async with self._session() as session:
                response = await session.call_tool(tool, arguments or {})
                if getattr(response, "isError", False):
                    raise ExecutionError(
                        "MCP tool reported an error",
                        tool=tool,
                        detail=_text_of(response)[:400],
                    )
                return _parse_content(response, tool)

        try:
            return asyncio.run(asyncio.wait_for(_inner(), timeout=DEFAULT_TIMEOUT_SECONDS))
        except TimeoutError as exc:
            raise ProviderTimeoutError(
                "MCP call timed out", tool=tool, timeout_seconds=DEFAULT_TIMEOUT_SECONDS
            ) from exc
        except (ConfigurationError, ExecutionError):
            raise
        except Exception as exc:  # noqa: BLE001 - translated, never swallowed
            raise ExecutionError(f"MCP call failed: {exc}", tool=tool) from exc

    def list_tools(self) -> list[str]:
        """Tools the server actually exposes — used by ``imperalx alpaca verify``."""
        if self._tool_cache is not None:
            return self._tool_cache

        async def _inner() -> list[str]:
            async with self._session() as session:
                listing = await session.list_tools()
                return [t.name for t in listing.tools]

        try:
            self._tool_cache = asyncio.run(_inner())
        except Exception as exc:  # noqa: BLE001
            raise ExecutionError(f"could not list MCP tools: {exc}", command=self.command) from exc
        return self._tool_cache

    # ---- account ----------------------------------------------------------

    def get_account(self) -> AccountInfo:
        payload = _as_mapping(self._call_tool("get_account_info"))
        return AccountInfo(
            account_number=str(payload.get("account_number", "")),
            equity=_f(payload.get("equity")),
            cash=_f(payload.get("cash")),
            buying_power=_f(payload.get("buying_power")),
            paper=True,
            options_trading_level=_i(payload.get("options_trading_level")),
            positions_count=len(self.get_positions()),
            raw=payload,
        )

    def get_positions(self) -> list[BrokerPosition]:
        payload = self._call_tool("get_positions")
        rows = payload if isinstance(payload, list) else _as_mapping(payload).get("positions", [])
        return [
            BrokerPosition(
                symbol=str(r.get("symbol", "")),
                quantity=_i(r.get("qty")) or 0,
                average_entry_price=_f(r.get("avg_entry_price")),
                market_value=_f(r.get("market_value")),
                unrealized_pnl=_f(r.get("unrealized_pl")),
                raw=r,
            )
            for r in rows
            if isinstance(r, dict)
        ]

    def get_orders(self, status: str = "open") -> list[dict[str, Any]]:
        payload = self._call_tool("get_orders", {"status": status})
        if isinstance(payload, list):
            return [r for r in payload if isinstance(r, dict)]
        return _as_mapping(payload).get("orders", [])

    def get_order(self, order_id: str) -> dict[str, Any]:
        return _as_mapping(self._call_tool("get_order", {"order_id": order_id}))

    def cancel_order(self, order_id: str) -> bool:
        self._call_tool("cancel_order", {"order_id": order_id})
        return True

    # ---- submission -------------------------------------------------------

    def _submit(self, request: OrderRequest) -> ExecutionResult:
        arguments: dict[str, Any] = {
            "underlying_symbol": request.symbol,
            "qty": request.quantity,
            "order_type": request.order_type,
            "time_in_force": request.time_in_force,
            "order_class": request.order_class,
            "client_order_id": request.client_order_id,
            "legs": [
                {
                    "symbol": leg.symbol,
                    "side": leg.side.value,
                    "ratio_qty": leg.quantity,
                    "position_intent": leg.position_intent.value,
                }
                for leg in request.legs
            ],
        }
        if request.limit_price is not None:
            arguments["limit_price"] = round(request.limit_price, 2)

        payload = _as_mapping(self._call_tool("place_option_market_order", arguments))
        status = _map_status(payload.get("status"))
        if status is OrderStatus.REJECTED:
            raise OrderRejectedError(
                "MCP server reported the order as rejected",
                order_id=payload.get("id"),
                detail=str(payload)[:300],
            )
        return ExecutionResult(
            accepted=True,
            status=status,
            order_id=str(payload.get("id") or "") or None,
            client_order_id=request.client_order_id,
            filled_quantity=_i(payload.get("filled_qty")) or 0,
            filled_avg_price=_f_or_none(payload.get("filled_avg_price")),
            submitted_at=utcnow(),
            provider=self.name,
            raw=payload,
            message="submitted via the Alpaca MCP server",
        )

    def health_check(self) -> dict[str, Any]:
        try:
            tools = self.list_tools()
        except ExecutionError as exc:
            return {
                "provider": self.name,
                "status": "error",
                "error": str(exc),
                "command": self.command,
            }
        base = super().health_check()
        base["command"] = self.command
        base["toolsets_requested"] = list(self.toolsets)
        base["tools_available"] = len(tools)
        base["tool_names"] = sorted(tools)[:25]
        return base


# ---------------------------------------------------------------------------


def _parse_content(response: Any, tool: str) -> Any:
    """MCP tools return content blocks; most Alpaca tools return JSON text."""
    content = getattr(response, "content", None) or []
    texts = [c.text for c in content if getattr(c, "type", "") == "text"]
    if not texts:
        structured = getattr(response, "structuredContent", None)
        if structured is not None:
            return structured
        raise MalformedResponseError("MCP tool returned no readable content", tool=tool)
    blob = "\n".join(texts).strip()
    try:
        return json.loads(blob)
    except json.JSONDecodeError:
        # Several Alpaca MCP tools return prose. Surface it rather than failing.
        return {"text": blob}


def _text_of(response: Any) -> str:
    content = getattr(response, "content", None) or []
    return "\n".join(getattr(c, "text", "") for c in content)


def _as_mapping(value: Any) -> dict[str, Any]:
    if isinstance(value, dict):
        return value
    raise MalformedResponseError(
        "expected a JSON object from the MCP tool", got=type(value).__name__
    )


_STATUS_MAP = {
    "new": OrderStatus.ACCEPTED,
    "accepted": OrderStatus.ACCEPTED,
    "pending_new": OrderStatus.PENDING,
    "partially_filled": OrderStatus.PARTIALLY_FILLED,
    "filled": OrderStatus.FILLED,
    "canceled": OrderStatus.CANCELLED,
    "cancelled": OrderStatus.CANCELLED,
    "expired": OrderStatus.EXPIRED,
    "rejected": OrderStatus.REJECTED,
}


def _map_status(raw: Any) -> OrderStatus:
    return _STATUS_MAP.get(str(raw or "").lower(), OrderStatus.PENDING)


def _f(value: Any) -> float:
    try:
        return float(value)
    except (TypeError, ValueError):
        return 0.0


def _f_or_none(value: Any) -> float | None:
    try:
        return float(value) if value not in (None, "") else None
    except (TypeError, ValueError):
        return None


def _i(value: Any) -> int | None:
    try:
        return int(float(value))
    except (TypeError, ValueError):
        return None


__all__ = ["DEFAULT_TOOLSETS", "AlpacaMCPExecutionProvider"]
