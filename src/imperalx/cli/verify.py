"""Alpaca paper-account verification (spec §29).

Read-only. Places no orders, cancels nothing, changes nothing. Every check
degrades to SKIP with an explanation when a prerequisite is missing, so running
this without credentials produces a useful report rather than a stack trace.
"""

from __future__ import annotations

from datetime import UTC, datetime, timedelta
from typing import Any

from imperalx.config import enforce_paper_mode, get_secrets, load_config
from imperalx.errors import ImperalXError, UnsafeModeError


def verify_alpaca(env: str = "paper") -> dict[str, Any]:
    checks: list[dict[str, Any]] = []

    def add(name: str, ok: bool | None, detail: str) -> None:
        checks.append({"name": name, "ok": ok, "detail": detail})

    secrets = get_secrets()

    # 1. credentials present
    add(
        "API credentials present",
        secrets.has_alpaca,
        "ALPACA_API_KEY and ALPACA_SECRET_KEY are set"
        if secrets.has_alpaca
        else "not set — copy .env.example to .env and fill them in",
    )

    # 2. configuration valid
    try:
        config = load_config(env)
        add("Configuration", True, f"env '{env}' loaded")
    except ImperalXError as exc:
        add("Configuration", False, str(exc))
        return {"env": env, "ok": False, "checks": checks}

    # 3. paper mode enforced — a FAIL here stops everything
    try:
        enforce_paper_mode(config, secrets)
        add(
            "Paper mode",
            True,
            f"ALPACA_PAPER={secrets.alpaca_paper}, base URL {secrets.alpaca_base_url}",
        )
    except UnsafeModeError as exc:
        add("Paper mode", False, str(exc))
        return {"env": env, "ok": False, "checks": checks}

    if not secrets.has_alpaca:
        for name in (
            "Account reachable",
            "Options capability",
            "Market data",
            "Positions",
            "Order endpoint",
        ):
            add(name, None, "skipped: no credentials")
        return {"env": env, "ok": all(c["ok"] is not False for c in checks), "checks": checks}

    # 4. account reachable
    provider = None
    try:
        from imperalx.execution.alpaca_api import AlpacaAPIExecutionProvider

        provider = AlpacaAPIExecutionProvider(config, secrets)
        account = provider.get_account()
        add(
            "Account reachable",
            True,
            f"account …{account.account_number[-4:]}, equity ${account.equity:,.2f}, "
            f"buying power ${account.buying_power:,.2f}",
        )
    except ImperalXError as exc:
        add("Account reachable", False, str(exc))
        for name in ("Options capability", "Positions", "Order endpoint"):
            add(name, None, "skipped: account unreachable")
        account = None

    # 5. options capability
    if provider is not None and account is not None:
        level = account.options_trading_level
        if level is None:
            add("Options capability", False, "the account reports no options trading level")
        elif level >= 3:
            add("Options capability", True, f"level {level} — multi-leg (mleg) orders supported")
        else:
            add(
                "Options capability",
                False,
                f"level {level} — multi-leg spreads need level 3. Long straddles and "
                f"strangles may work; verticals and condors will be rejected.",
            )

    # 6. market data
    try:
        from imperalx.data.alpaca import AlpacaDataProvider

        data = AlpacaDataProvider(config, secrets)
        symbol = config.universe.symbols[0]
        now = datetime.now(tz=UTC)
        bars = data.get_bars(symbol, (now - timedelta(days=10)).date(), now.date())
        add(
            "Market data",
            True,
            f"{len(bars)} bars for {symbol}, latest close {bars[-1].close:,.2f}",
        )
    except ImperalXError as exc:
        add("Market data", False, str(exc))

    # 7. option chain
    try:
        from imperalx.data.alpaca import AlpacaDataProvider

        data = AlpacaDataProvider(config, secrets)
        symbol = config.universe.symbols[0]
        chain = data.get_option_chain(symbol, datetime.now(tz=UTC))
        quoted = sum(1 for c in chain.contracts if c.is_quoted)
        add(
            "Option chain",
            quoted > 0,
            f"{len(chain.contracts)} contracts, {quoted} with a two-sided quote, "
            f"{len(chain.expirations)} expirations",
        )
    except ImperalXError as exc:
        add("Option chain", False, str(exc))

    # 8. positions
    if provider is not None:
        try:
            positions = provider.get_positions()
            add("Positions", True, f"{len(positions)} open position(s)")
        except ImperalXError as exc:
            add("Positions", False, str(exc))

    # 9. order endpoint (read-only)
    if provider is not None:
        try:
            orders = provider.get_orders("open")
            add(
                "Order endpoint",
                True,
                f"reachable; {len(orders)} open order(s). No order was placed.",
            )
        except ImperalXError as exc:
            add("Order endpoint", False, str(exc))

    return {"env": env, "ok": all(c["ok"] is not False for c in checks), "checks": checks}


__all__ = ["verify_alpaca"]
