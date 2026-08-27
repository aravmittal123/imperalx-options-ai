"""Alpaca CLI execution provider (spec §28).

A thin, defensive wrapper around the ``alpaca`` command-line tool, used as a
diagnostic fallback and an automation path for environments where a Python SDK
is inconvenient.

The Alpaca CLI is an active preview interface, so its command syntax and JSON
shape can change.  Two consequences shape this file:

* **Nothing outside this module knows the CLI exists.**  Command strings are
  built in one place (:meth:`_run`) and every response is normalised into the
  same :class:`~imperalx.execution.base.ExecutionResult` the other providers
  return.  If the CLI changes, this file changes and nothing else does.
* **Command shape is configurable and version-checked.**  ``imperalx alpaca
  verify`` reports the detected CLI version, so a syntax break shows up as a
  clear diagnostic rather than as a mysterious parse failure mid-session.

Subprocess handling follows the spec's requirements literally: an explicit
timeout, exit-code checking, JSON parsing with a structured error on failure,
stderr captured and attached to the exception, and never a shell string that
interpolates untrusted input.
"""

from __future__ import annotations

import json
import shutil
import subprocess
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

DEFAULT_TIMEOUT_SECONDS = 45


class AlpacaCLIExecutionProvider(ExecutionProvider):
    """Execution through the Alpaca CLI binary."""

    name = "alpaca_cli"
    supports_multileg = True

    def __init__(self, config: AppConfig, secrets: Secrets | None = None) -> None:
        super().__init__(config, secrets)
        self.binary = self.secrets.alpaca_cli_path
        resolved = shutil.which(self.binary)
        if resolved is None:
            raise ConfigurationError(
                "Alpaca CLI not found on PATH. Install it, or set ALPACA_CLI_PATH "
                "to the binary's location. See docs/cli_setup.md.",
                binary=self.binary,
            )
        self.binary = resolved
        self.log.info("alpaca CLI provider ready", binary=self.binary)

    # ---- subprocess plumbing ----------------------------------------------

    def _run(
        self, args: list[str], *, timeout: int = DEFAULT_TIMEOUT_SECONDS, parse_json: bool = True
    ) -> Any:
        """Run one CLI command. Never uses a shell; arguments are passed as a list."""
        command = [self.binary, *args]
        env_note = {"paper": True}
        try:
            completed = subprocess.run(  # noqa: S603 - fixed binary, list args, no shell
                command,
                capture_output=True,
                text=True,
                timeout=timeout,
                check=False,
                env=self._env(),
            )
        except subprocess.TimeoutExpired as exc:
            raise ProviderTimeoutError(
                "alpaca CLI command timed out",
                command=" ".join(args),
                timeout_seconds=timeout,
            ) from exc
        except OSError as exc:
            raise ExecutionError(
                "could not execute the alpaca CLI", command=" ".join(args), error=str(exc)
            ) from exc

        if completed.returncode != 0:
            stderr = (completed.stderr or "").strip()
            lowered = stderr.lower()
            if "reject" in lowered or "insufficient" in lowered:
                raise OrderRejectedError(
                    "alpaca CLI reported a rejection",
                    command=" ".join(args),
                    exit_code=completed.returncode,
                    stderr=stderr[:400],
                )
            raise ExecutionError(
                "alpaca CLI command failed",
                command=" ".join(args),
                exit_code=completed.returncode,
                stderr=stderr[:400],
                **env_note,
            )

        if not parse_json:
            return completed.stdout

        stdout = (completed.stdout or "").strip()
        if not stdout:
            raise MalformedResponseError(
                "alpaca CLI returned no output where JSON was expected",
                command=" ".join(args),
            )
        try:
            return json.loads(stdout)
        except json.JSONDecodeError as exc:
            raise MalformedResponseError(
                "alpaca CLI output was not valid JSON",
                command=" ".join(args),
                output=stdout[:400],
                error=str(exc),
            ) from exc

    def _env(self) -> dict[str, str]:
        import os

        env = dict(os.environ)
        if self.secrets.alpaca_api_key:
            env["APCA_API_KEY_ID"] = self.secrets.alpaca_api_key
        if self.secrets.alpaca_secret_key:
            env["APCA_API_SECRET_KEY"] = self.secrets.alpaca_secret_key
        # Pin the endpoint on every invocation so a stale CLI profile cannot
        # point this at anything but paper.
        env["APCA_API_BASE_URL"] = "https://paper-api.alpaca.markets"
        return env

    def version(self) -> str:
        try:
            raw = self._run(["--version"], timeout=10, parse_json=False)
            return str(raw).strip()
        except ExecutionError as exc:
            return f"unknown ({exc.message})"

    # ---- account ----------------------------------------------------------

    def get_account(self) -> AccountInfo:
        data = self._run(["account", "get", "--output", "json"])
        payload = data if isinstance(data, dict) else {}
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
        data = self._run(["position", "list", "--output", "json"])
        rows = data if isinstance(data, list) else data.get("positions", [])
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
        ]

    def get_orders(self, status: str = "open") -> list[dict[str, Any]]:
        data = self._run(["order", "list", "--status", status, "--output", "json"])
        return data if isinstance(data, list) else data.get("orders", [])

    def get_order(self, order_id: str) -> dict[str, Any]:
        data = self._run(["order", "get", order_id, "--output", "json"])
        if not isinstance(data, dict):
            raise MalformedResponseError("expected an order object", order_id=order_id)
        return data

    def cancel_order(self, order_id: str) -> bool:
        self._run(["order", "cancel", order_id], parse_json=False)
        return True

    # ---- submission -------------------------------------------------------

    def _submit(self, request: OrderRequest) -> ExecutionResult:
        args = [
            "order",
            "create",
            "--symbol",
            request.symbol,
            "--qty",
            str(request.quantity),
            "--type",
            request.order_type,
            "--time-in-force",
            request.time_in_force,
            "--order-class",
            request.order_class,
            "--client-order-id",
            request.client_order_id,
            "--output",
            "json",
        ]
        if request.limit_price is not None:
            args += ["--limit-price", f"{request.limit_price:.2f}"]
        for leg in request.legs:
            args += [
                "--leg",
                f"symbol={leg.symbol},side={leg.side.value},"
                f"ratio_qty={leg.quantity},position_intent={leg.position_intent.value}",
            ]

        data = self._run(args, timeout=self.config.execution.poll_timeout_seconds)
        payload = data if isinstance(data, dict) else {}
        status = _map_status(payload.get("status"))
        if status is OrderStatus.REJECTED:
            raise OrderRejectedError(
                "alpaca CLI reported the order as rejected",
                order_id=payload.get("id"),
                reason=payload.get("status"),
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
            message="submitted via the alpaca CLI",
        )

    def health_check(self) -> dict[str, Any]:
        base = super().health_check()
        base["cli_binary"] = self.binary
        base["cli_version"] = self.version()
        base["note"] = (
            "the Alpaca CLI is a preview interface; command syntax may change "
            "between versions and is isolated to this module"
        )
        return base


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


__all__ = ["AlpacaCLIExecutionProvider"]
