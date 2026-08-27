"""Diagnostic commands: ``imperalx doctor``, ``imperalx data``, ``imperalx alpaca``.

``doctor`` is the command a new teammate runs first, so its output has to be
readable and honest: a missing optional dependency is a SKIP with a note, not a
FAIL, because the quant core and the backtester genuinely do run without
credentials, without ``alpaca-py``, and without an LLM key.
"""

from __future__ import annotations

import importlib.util
import json
import sys
from datetime import UTC, datetime
from typing import Any

import typer
from rich.console import Console
from rich.table import Table

from imperalx.config import LIVE_OVERRIDE_ENV, enforce_paper_mode, get_secrets, load_config
from imperalx.errors import ImperalXError, UnsafeModeError

console = Console()
err_console = Console(stderr=True)

data_app = typer.Typer(help="Fetch and inspect market data.", no_args_is_help=True)
alpaca_app = typer.Typer(help="Verify Alpaca connectivity (paper only).", no_args_is_help=True)


# ---------------------------------------------------------------------------
# doctor
# ---------------------------------------------------------------------------


def run_doctor(env: str = "default") -> dict[str, Any]:
    """Run every prerequisite check. Returns a JSON-safe report."""
    checks: list[dict[str, Any]] = []

    def add(name: str, ok: bool | None, detail: str) -> None:
        checks.append({"name": name, "ok": ok, "detail": detail})

    # ---- python ----
    v = sys.version_info
    ok_python = (v.major, v.minor) >= (3, 11)
    add(
        "Python",
        ok_python,
        f"{v.major}.{v.minor}.{v.micro}" + ("" if ok_python else " — 3.11+ required"),
    )

    # ---- required dependencies ----
    required = ["pydantic", "numpy", "pandas", "yaml", "typer", "rich"]
    missing = [m for m in required if importlib.util.find_spec(m) is None]
    add(
        "Dependencies (core)",
        not missing,
        "all present"
        if not missing
        else f"missing: {', '.join(missing)} — run: pip install -r requirements-core.txt",
    )

    # ---- optional dependencies ----
    for label, module, extra in (
        ("alpaca-py", "alpaca", "imperalx[alpaca]"),
        ("LangGraph", "langgraph", "imperalx[llm]"),
        ("Streamlit", "streamlit", "imperalx[dashboard]"),
        ("matplotlib", "matplotlib", "imperalx[research]"),
        ("MCP client", "mcp", "mcp"),
    ):
        present = importlib.util.find_spec(module) is not None
        add(
            f"Optional: {label}",
            True if present else None,
            # Escape the bracket so rich does not read `[alpaca]` as markup.
            "installed"
            if present
            else f"not installed — pip install '{extra}' (only needed for that path)".replace(
                "[", r"\["
            ),
        )

    # ---- configuration ----
    config = None
    try:
        config = load_config(env)
        add("Configuration", True, f"env '{env}' loaded and validated")
    except ImperalXError as exc:
        add("Configuration", False, str(exc))

    # ---- strategies ----
    if config is not None:
        try:
            from imperalx.strategies.registry import load_from_config

            registry = load_from_config(config, strict=False)
            ok = not registry.failures
            detail = f"{len(registry)} loaded" + (
                "" if ok else f", {len(registry.failures)} FAILED: {list(registry.failures)}"
            )
            add("Strategy registry", ok, detail)
        except ImperalXError as exc:
            add("Strategy registry", False, str(exc))

    # ---- secrets ----
    secrets = get_secrets()
    add(
        "Alpaca credentials",
        True if secrets.has_alpaca else None,
        "present"
        if secrets.has_alpaca
        else "not set — the quant core, backtester and tests all run without them",
    )
    add(
        "LLM credentials",
        True if secrets.has_llm else None,
        "present"
        if secrets.has_llm
        else "not set — agent narration is disabled; every quantitative path still works",
    )

    # ---- paper mode: the check that must never be SKIP ----
    if config is not None:
        try:
            enforce_paper_mode(config, secrets)
            add(
                "Paper mode",
                True,
                f"enforced (execution.mode={config.execution.mode}, ALPACA_PAPER={secrets.alpaca_paper})",
            )
        except UnsafeModeError as exc:
            add("Paper mode", False, str(exc))
    import os

    if os.environ.get(LIVE_OVERRIDE_ENV):
        add(
            "Live override",
            False,
            f"{LIVE_OVERRIDE_ENV} is set — unset it; live trading is not implemented",
        )

    # ---- data provider ----
    if config is not None:
        try:
            from imperalx.data.base import build_provider

            provider = build_provider(config, secrets)
            health = provider.health_check()
            add(
                "Data provider",
                health.get("status") == "ok",
                f"{provider.name}: {health.get('mode', health.get('status'))}",
            )
        except ImperalXError as exc:
            add("Data provider", False, str(exc))

    # ---- writable directories ----
    if config is not None:
        try:
            config.runtime.artifact_dir.mkdir(parents=True, exist_ok=True)
            (config.runtime.artifact_dir / ".write_test").write_text("ok", encoding="utf-8")
            (config.runtime.artifact_dir / ".write_test").unlink()
            add("Artifact directory", True, str(config.runtime.artifact_dir))
        except OSError as exc:
            add("Artifact directory", False, f"{config.runtime.artifact_dir}: {exc}")

    required_ok = all(c["ok"] is not False for c in checks)
    return {"env": env, "ok": required_ok, "checks": checks}


# ---------------------------------------------------------------------------
# data
# ---------------------------------------------------------------------------


@data_app.command("fetch")
def data_fetch(
    symbol: str = typer.Option(..., "--symbol", "-s"),
    env: str = typer.Option("default", "--env", "-e"),
    days: int = typer.Option(30, "--days", "-d"),
    asof: str = typer.Option("", "--asof"),
) -> None:
    """Fetch bars and show the most recent ones."""
    from datetime import timedelta

    from imperalx.data.base import build_provider
    from imperalx.logging import configure_logging

    config = load_config(env)
    configure_logging("WARNING", force=True)
    provider = build_provider(config, get_secrets())
    end = datetime.fromisoformat(asof).date() if asof else datetime.now(tz=UTC).date()
    try:
        bars = provider.get_bars(symbol.upper(), end - timedelta(days=days * 2), end)
    except ImperalXError as exc:
        err_console.print(f"[red]{exc}[/]")
        raise typer.Exit(1) from exc

    table = Table(title=f"{symbol.upper()} — last {min(days, len(bars))} bars")
    for col in ("Date", "Open", "High", "Low", "Close", "Volume"):
        table.add_column(col, justify="right" if col != "Date" else "left")
    for bar in bars[-days:]:
        table.add_row(
            f"{bar.timestamp:%Y-%m-%d}",
            f"{bar.open:,.2f}",
            f"{bar.high:,.2f}",
            f"{bar.low:,.2f}",
            f"{bar.close:,.2f}",
            f"{bar.volume:,.0f}",
        )
    console.print(table)


@data_app.command("chain")
def data_chain(
    symbol: str = typer.Option(..., "--symbol", "-s"),
    env: str = typer.Option("default", "--env", "-e"),
    asof: str = typer.Option("", "--asof"),
    expiration: str = typer.Option("", "--expiration"),
) -> None:
    """Show the analysed option chain for one expiration."""
    from imperalx.data.base import build_provider
    from imperalx.logging import configure_logging
    from imperalx.options import liquidity as liq
    from imperalx.options.chain import ChainAnalyzer

    config = load_config(env)
    configure_logging("WARNING", force=True)
    provider = build_provider(config, get_secrets())
    when = datetime.fromisoformat(asof).replace(tzinfo=UTC) if asof else datetime.now(tz=UTC)

    try:
        chain = provider.get_option_chain(symbol.upper(), when)
        analyzer = ChainAnalyzer(config)
        target = datetime.fromisoformat(expiration).date() if expiration else None
        view = analyzer.build_view(chain, when, expiration=target)
    except ImperalXError as exc:
        err_console.print(f"[red]{exc}[/]")
        raise typer.Exit(1) from exc

    console.print(
        f"\n[bold]{view.underlying}[/] @ {view.underlying_price:,.2f} — "
        f"expiration {view.expiration} ({view.dte}d)"
    )
    console.print(f"  {view.selection_reason}")
    console.print(f"  Structure liquidity: {liq.summarize(view.liquidity)}\n")

    table = Table()
    for col in (
        "Strike",
        "Call bid",
        "Call ask",
        "Call Δ",
        "Call IV",
        "Put bid",
        "Put ask",
        "Put Δ",
        "Put IV",
        "OI",
    ):
        table.add_column(col, justify="right")
    calls = {c.strike: c for c in view.calls}
    puts = {p.strike: p for p in view.puts}
    for strike in view.strikes:
        c, p = calls.get(strike), puts.get(strike)
        style = (
            "bold cyan"
            if abs(strike - view.underlying_price) < view.underlying_price * 0.01
            else ""
        )
        table.add_row(
            f"{strike:,.2f}",
            f"{c.quote.bid:.2f}" if c and c.quote else "—",
            f"{c.quote.ask:.2f}" if c and c.quote else "—",
            f"{c.greeks.delta:.3f}" if c and c.greeks.delta is not None else "—",
            f"{c.implied_volatility:.1%}" if c and c.implied_volatility else "—",
            f"{p.quote.bid:.2f}" if p and p.quote else "—",
            f"{p.quote.ask:.2f}" if p and p.quote else "—",
            f"{p.greeks.delta:.3f}" if p and p.greeks.delta is not None else "—",
            f"{p.implied_volatility:.1%}" if p and p.implied_volatility else "—",
            f"{max(c.open_interest if c else 0, p.open_interest if p else 0):,}",
            style=style,
        )
    console.print(table)


# ---------------------------------------------------------------------------
# alpaca
# ---------------------------------------------------------------------------


@alpaca_app.command("verify")
def alpaca_verify(
    env: str = typer.Option("paper", "--env", "-e"),
    as_json: bool = typer.Option(False, "--json"),
) -> None:
    """Verify Alpaca paper connectivity (spec §29).

    Checks credentials, paper mode, account reachability, options capability,
    market data, positions and the order endpoint. Places no orders.
    """
    from imperalx.cli.verify import verify_alpaca

    report = verify_alpaca(env)
    if as_json:
        console.print_json(json.dumps(report, default=str))
        raise typer.Exit(code=0 if report["ok"] else 1)

    table = Table(title=f"Alpaca verification — env '{env}'")
    table.add_column("Check", style="bold")
    table.add_column("Status", justify="center")
    table.add_column("Detail", overflow="fold")
    for check in report["checks"]:
        status = (
            "[green]PASS[/]"
            if check["ok"]
            else ("[yellow]SKIP[/]" if check["ok"] is None else "[red]FAIL[/]")
        )
        table.add_row(check["name"], status, check["detail"])
    console.print(table)
    raise typer.Exit(code=0 if report["ok"] else 1)


@alpaca_app.command("tools")
def alpaca_tools(env: str = typer.Option("paper", "--env", "-e")) -> None:
    """List the tools exposed by the configured Alpaca MCP server."""
    from imperalx.execution.alpaca_mcp import AlpacaMCPExecutionProvider

    config = load_config(env)
    try:
        provider = AlpacaMCPExecutionProvider(config, get_secrets())
        health = provider.health_check()
    except ImperalXError as exc:
        err_console.print(f"[red]{exc}[/]")
        raise typer.Exit(1) from exc
    console.print_json(json.dumps(health, default=str))


__all__ = ["alpaca_app", "data_app", "run_doctor"]
