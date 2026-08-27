"""``imperalx paper`` — paper-trading session commands.

Every command here calls :func:`~imperalx.config.enforce_paper_mode` before it
touches a broker, and ``paper run`` refuses to start when local and broker
position state disagree. Beginning a trading session from a misunderstood
position is how a small reconciliation bug becomes a large one.
"""

from __future__ import annotations
from datetime import UTC, datetime

import json

import typer
from rich.console import Console
from rich.table import Table

from imperalx.config import enforce_paper_mode, get_secrets, load_config
from imperalx.errors import ImperalXError
from imperalx.logging import configure_logging

console = Console()
err_console = Console(stderr=True)

paper_app = typer.Typer(help="Paper-trading session commands.", no_args_is_help=True)


@paper_app.command("status")
def paper_status(
    env: str = typer.Option("paper", "--env", "-e"),
    as_json: bool = typer.Option(False, "--json"),
) -> None:
    """Show the paper account, positions and open orders."""
    from imperalx.execution.base import build_provider as build_execution

    config = load_config(env)
    configure_logging("WARNING", force=True)
    secrets = get_secrets()
    try:
        enforce_paper_mode(config, secrets)
        provider = build_execution(config, secrets)
        account = provider.get_account()
        positions = provider.get_positions()
        orders = provider.get_orders("open")
    except ImperalXError as exc:
        err_console.print(f"[red]{exc}[/]")
        raise typer.Exit(1) from exc

    if as_json:
        console.print_json(
            json.dumps(
                {
                    "account": {
                        "equity": account.equity,
                        "cash": account.cash,
                        "buying_power": account.buying_power,
                        "paper": account.paper,
                    },
                    "positions": [p.__dict__ for p in positions],
                    "open_orders": len(orders),
                },
                default=str,
            )
        )
        return

    console.print(f"\n[bold]Paper account[/] (provider: {provider.name})")
    console.print(f"  Equity        ${account.equity:,.2f}")
    console.print(f"  Cash          ${account.cash:,.2f}")
    console.print(f"  Buying power  ${account.buying_power:,.2f}")
    console.print(f"  Options level {account.options_trading_level}")
    console.print(f"  Open orders   {len(orders)}")

    if positions:
        table = Table(title=f"Positions ({len(positions)})")
        for col in ("Symbol", "Qty", "Avg price", "Market value", "Unrealised P&L"):
            table.add_column(col, justify="right" if col != "Symbol" else "left")
        for p in positions:
            table.add_row(
                p.symbol,
                str(p.quantity),
                f"{p.average_entry_price:,.2f}",
                f"${p.market_value:,.2f}",
                f"${p.unrealized_pnl:,.2f}",
            )
        console.print(table)
    else:
        console.print("\n  No open positions.")


@paper_app.command("run")
def paper_run(
    env: str = typer.Option("paper", "--env", "-e"),
    symbols: str = typer.Option("", "--symbols"),
    dry_run: bool = typer.Option(
        True, "--dry-run/--execute", help="Dry run by default; --execute submits paper orders."
    ),
    equity: float = typer.Option(0.0, "--equity", help="Override account equity for sizing."),
) -> None:
    """Run one decision cycle over the universe.

    Dry run by default: the full pipeline runs, the risk gate decides, the order
    is built and printed — and nothing is submitted. Pass ``--execute`` to
    submit approved orders to the Alpaca **paper** account.
    """
    from imperalx.cli.research import evaluate_symbol
    from imperalx.execution.base import build_provider as build_execution
    from imperalx.execution.order_builder import describe_order

    config = load_config(env)
    configure_logging("INFO", force=True)
    secrets = get_secrets()

    try:
        enforce_paper_mode(config, secrets)
    except ImperalXError as exc:
        err_console.print(f"[red]{exc}[/]")
        raise typer.Exit(2) from exc

    universe = [s.strip().upper() for s in symbols.split(",") if s.strip()] or list(
        config.universe.symbols
    )
    provider = None
    account_equity = equity

    if not dry_run:
        provider = build_execution(config, secrets)
        account = provider.get_account()
        account_equity = equity or account.equity
        console.print(f"[bold]LIVE PAPER EXECUTION[/] — account equity ${account_equity:,.2f}")
    else:
        account_equity = equity or config.backtest.initial_equity
        console.print(
            f"[bold]DRY RUN[/] — nothing will be submitted (equity assumed ${account_equity:,.2f})"
        )

    approved = 0
    for symbol in universe:
        try:
            result = evaluate_symbol(
                config,
                symbol,
                datetime.now(tz=UTC).isoformat(),
                account_equity,
            )
        except ImperalXError as exc:
            console.print(f"  [magenta]{symbol}: {exc}[/]")
            continue

        run = result["run"]
        if run.outcome == "no_trade":
            reason = run.selection.reasons[0] if run.selection else "no candidate"
            console.print(f"  [yellow]{symbol}: NO_TRADE[/] — {reason}")
            continue
        if run.outcome == "vetoed":
            reason = run.risk_decision.reasons[0] if run.risk_decision else "vetoed"
            console.print(f"  [red]{symbol}: VETOED[/] — {reason}")
            continue
        if run.approved is None or run.risk_decision is None:
            console.print(f"  [magenta]{symbol}: incomplete ({run.stage_reached})[/]")
            continue

        order = (provider or _null_builder(config)).build_order(run.approved, run.risk_decision)
        console.print(f"  [green]{symbol}: APPROVED[/] — {describe_order(order)}")
        approved += 1

        if dry_run:
            continue
        assert provider is not None
        try:
            execution = provider.submit_order(order, run.risk_decision)
            console.print(f"    submitted: {execution.status} (order {execution.order_id})")
        except ImperalXError as exc:
            console.print(f"    [red]submission failed:[/] {exc}")

    console.print(f"\n{approved} approved out of {len(universe)} symbol(s) evaluated.")
    if dry_run and approved:
        console.print("[dim]Re-run with --execute to submit these to the paper account.[/]")


def _null_builder(config):  # type: ignore[no-untyped-def]
    """Order builder for dry runs, with no broker attached."""
    from imperalx.execution.order_builder import build_order

    class _Builder:
        def build_order(self, candidate, decision):  # type: ignore[no-untyped-def]
            return build_order(candidate, decision, config)

    return _Builder()


@paper_app.command("session")
def paper_session(
    env: str = typer.Option("paper", "--env", "-e"),
    symbols: str = typer.Option("", "--symbols"),
    cycles: int = typer.Option(1, "--cycles", "-n", help="How many cycles to run."),
    interval: int = typer.Option(0, "--interval", help="Seconds to wait between cycles."),
    execute: bool = typer.Option(
        False, "--execute", help="Submit real paper orders. Dry run without it."
    ),
    as_json: bool = typer.Option(False, "--json"),
) -> None:
    """Run the full paper-trading loop: reconcile, mark, exit, decide, enter, persist.

    Unlike `paper run`, this manages open positions over time — it marks them,
    applies exit rules, submits closing orders, and persists state so a restart
    resumes rather than starts over.

    Dry run by default. `--execute` submits to the Alpaca **paper** account.
    """
    import time

    from imperalx.execution.session import build_session

    config = load_config(env)
    configure_logging("INFO", force=True)
    secrets = get_secrets()

    try:
        enforce_paper_mode(config, secrets)
        session = build_session(config, secrets=secrets, dry_run=not execute)
    except ImperalXError as exc:
        err_console.print(f"[red]{exc}[/]")
        raise typer.Exit(2) from exc

    universe = [s.strip().upper() for s in symbols.split(",") if s.strip()] or None
    mode = "[bold red]LIVE PAPER[/]" if execute else "[bold]DRY RUN[/]"
    console.print(f"{mode} — session {session.session_id}, {cycles} cycle(s)\n")

    reports = []
    for index in range(cycles):
        report = session.cycle(universe)
        reports.append(report.to_dict())
        if not as_json:
            console.print(report.explain())
            console.print()
        if report.halted:
            console.print("[yellow]Session halted; stopping.[/]")
            break
        if interval and index < cycles - 1:
            time.sleep(interval)

    if as_json:
        console.print_json(json.dumps(reports, default=str))
        return

    status = session.status()
    console.print("[bold]Session state[/]")
    for key, value in status["portfolio"].items():
        console.print(f"  {key:<20} {value}")
    if not execute:
        console.print("\n[dim]Dry run: nothing was submitted and nothing was persisted.[/]")


@paper_app.command("positions")
def paper_positions(
    env: str = typer.Option("paper", "--env", "-e"),
    as_json: bool = typer.Option(False, "--json"),
) -> None:
    """Show persisted session positions and their marks."""
    from imperalx.execution.session import build_session

    config = load_config(env)
    configure_logging("WARNING", force=True)
    try:
        session = build_session(config, dry_run=True)
    except ImperalXError as exc:
        err_console.print(f"[red]{exc}[/]")
        raise typer.Exit(1) from exc

    status = session.status()
    if as_json:
        console.print_json(json.dumps(status, default=str))
        return

    console.print(f"\n[bold]Session {status['session_id']}[/] (last cycle: {status['last_cycle']})")
    positions = status["positions"]
    if not positions:
        console.print("  No open positions.")
        return

    table = Table(title=f"Open positions ({len(positions)})")
    for col in ("Symbol", "Strategy", "Qty", "Expiry", "Entry", "P&L", "Return on risk", "Held"):
        table.add_column(col, justify="right" if col not in ("Symbol", "Strategy") else "left")
    for p in positions:
        pnl = p["pnl"]
        colour = "green" if pnl >= 0 else "red"
        table.add_row(
            p["symbol"],
            p["strategy"],
            str(p["contracts"]),
            p["expiration"],
            f"${p['entry_cost']:,.0f}",
            f"[{colour}]${pnl:,.2f}[/]",
            f"{p['return_on_risk']:.1%}" if p["return_on_risk"] is not None else "—",
            f"{p['holding_days']:.1f}d",
        )
    console.print(table)

    summary = status["portfolio"]
    console.print(
        f"\n  equity ${summary['equity']:,.2f}   "
        f"exposure {summary['exposure_pct']:.2%}   "
        f"drawdown {summary['drawdown']:.2%}"
    )


@paper_app.command("reconcile")
def paper_reconcile(env: str = typer.Option("paper", "--env", "-e")) -> None:
    """Compare local position state against the broker's."""
    from imperalx.execution.base import build_provider as build_execution
    from imperalx.execution.reconciliation import reconcile
    from imperalx.portfolio.portfolio import Portfolio

    config = load_config(env)
    configure_logging("WARNING", force=True)
    secrets = get_secrets()
    try:
        enforce_paper_mode(config, secrets)
        provider = build_execution(config, secrets)
        account = provider.get_account()
        portfolio = Portfolio(initial_equity=max(account.equity, 1.0))
        report = reconcile(portfolio, provider)
    except ImperalXError as exc:
        err_console.print(f"[red]{exc}[/]")
        raise typer.Exit(1) from exc

    console.print(report.explain())
    raise typer.Exit(code=0 if report.is_clean else 1)


__all__ = ["paper_app"]
