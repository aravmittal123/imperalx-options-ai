"""``imperalx backtest`` — run a backtest and write the report set."""

from __future__ import annotations

import json
from datetime import date
from pathlib import Path

import typer
from rich.console import Console
from rich.table import Table

from imperalx.backtesting.engine import BacktestEngine
from imperalx.backtesting.reports import write_all
from imperalx.config import load_config
from imperalx.data.base import build_provider
from imperalx.data.feature_store import FeatureStore
from imperalx.errors import ImperalXError
from imperalx.logging import AuditLog, configure_logging

console = Console()
err_console = Console(stderr=True)


def backtest_app(
    env: str = typer.Option("backtest", "--env", "-e", help="Configuration environment."),
    symbols: str = typer.Option(
        "", "--symbols", help="Comma-separated; defaults to the configured universe."
    ),
    start: str = typer.Option("", "--start", help="ISO start date."),
    end: str = typer.Option("", "--end", help="ISO end date."),
    every: int = typer.Option(1, "--every", help="Make decisions every N trading days."),
    output: str = typer.Option("", "--output", "-o", help="Report directory."),
    fresh: bool = typer.Option(
        True, "--fresh/--keep-journal", help="Start from an empty trade journal."
    ),
    as_json: bool = typer.Option(False, "--json"),
    quiet: bool = typer.Option(False, "--quiet", "-q"),
) -> None:
    """Run a walk-forward backtest and write the report set.

    Results from the bundled synthetic data measure whether the machinery works,
    not whether a strategy has edge. The generated report says so at the top.
    """
    config = load_config(env)
    configure_logging("ERROR" if quiet else "WARNING", force=True)

    universe = [s.strip().upper() for s in symbols.split(",") if s.strip()] or list(
        config.universe.symbols
    )
    start_date = date.fromisoformat(start) if start else None
    end_date = date.fromisoformat(end) if end else None
    out_dir = Path(output) if output else config.runtime.artifact_dir / "backtest"

    store = FeatureStore(config.runtime.feature_store)
    if fresh:
        # A backtest that reads a journal it is also writing would let the
        # historical-performance term see its own results. Start clean.
        store.clear()

    provider = build_provider(config)
    engine = BacktestEngine(
        config, provider, feature_store=store, audit=AuditLog(config.logging.audit_log)
    )

    console.print(
        f"Backtesting {len(universe)} symbol(s) — decisions every {every} trading day(s)…"
    )
    try:
        result = engine.run(
            universe, start_date, end_date, decision_frequency_days=every, progress=not quiet
        )
    except ImperalXError as exc:
        err_console.print(f"[red]Backtest failed:[/] {exc}")
        raise typer.Exit(1) from exc

    synthetic = config.data.provider == "fixture"
    written = write_all(result, out_dir, synthetic=synthetic)
    summary = result.summary()

    if as_json:
        console.print_json(
            json.dumps(
                {"summary": summary, "reports": {k: str(v) for k, v in written.items()}},
                default=str,
            )
        )
        return

    _render(result, summary, written, synthetic)


def _render(result, summary, written, synthetic: bool) -> None:  # type: ignore[no-untyped-def]
    m = summary["metrics"]

    if synthetic:
        console.print(
            "\n[yellow bold]Synthetic data.[/] These numbers show that the pipeline runs "
            "end to end. They are not evidence about strategy performance in real markets."
        )

    console.print("\n[bold]Decisions[/]")
    dt = Table(show_header=True)
    dt.add_column("Outcome")
    dt.add_column("Count", justify="right")
    dt.add_column("Share", justify="right")
    total = sum(summary["decisions"].values()) or 1
    for outcome, count in sorted(summary["decisions"].items(), key=lambda kv: -kv[1]):
        dt.add_row(outcome, str(count), f"{count / total:.1%}")
    console.print(dt)

    console.print("\n[bold]Performance[/]")
    pt = Table(show_header=True)
    pt.add_column("Metric")
    pt.add_column("Value", justify="right")
    for label, key, fmt in (
        ("Trades", "trades", "{}"),
        ("Total P&L", "total_pnl", "${:,.2f}"),
        ("Total return", "total_return", "{:.2%}"),
        ("Win rate", "win_rate", "{:.1%}"),
        ("Profit factor", "profit_factor", "{:.2f}"),
        ("Max drawdown", "max_drawdown", "{:.2%}"),
        ("Average win", "average_win", "${:,.2f}"),
        ("Average loss", "average_loss", "${:,.2f}"),
        ("Tail loss (worst 5%)", "tail_loss_p95", "${:,.2f}"),
        ("Sharpe-like*", "sharpe_like", "{:.2f}"),
        ("Fees paid", "fees_paid", "${:,.2f}"),
        ("Slippage paid", "slippage_paid", "${:,.2f}"),
    ):
        value = m.get(key)
        pt.add_row(label, "—" if value is None else fmt.format(value))
    console.print(pt)
    console.print("[dim]* not a Sharpe ratio — see the report for why[/]")

    console.print("\n[bold]In-sample vs out-of-sample[/]")
    ot = Table(show_header=True)
    ot.add_column("Metric")
    ot.add_column("In-sample", justify="right")
    ot.add_column("Out-of-sample", justify="right")
    for label, key in (
        ("Trades", "trades"),
        ("Total P&L", "total_pnl"),
        ("Win rate", "win_rate"),
        ("Profit factor", "profit_factor"),
    ):
        i, o = summary["in_sample"].get(key), summary["out_of_sample"].get(key)
        ot.add_row(label, "—" if i is None else f"{i:,.4g}", "—" if o is None else f"{o:,.4g}")
    console.print(ot)

    by_strategy = result.by_strategy()
    if by_strategy:
        console.print("\n[bold]By strategy[/]")
        st = Table(show_header=True)
        for col in ("Strategy", "Trades", "P&L", "Win rate", "Profit factor"):
            st.add_column(col, justify="right" if col != "Strategy" else "left")
        for name, sm in sorted(by_strategy.items(), key=lambda kv: -kv[1].total_pnl):
            st.add_row(
                name,
                str(sm.trades),
                f"${sm.total_pnl:,.2f}",
                f"{sm.win_rate:.1%}" if sm.win_rate is not None else "—",
                f"{sm.profit_factor:.2f}" if sm.profit_factor is not None else "—",
            )
        console.print(st)

    if m.get("caveats"):
        console.print("\n[yellow]Caveats:[/]")
        for caveat in m["caveats"]:
            console.print(f"  · {caveat}")

    if result.errors:
        console.print(f"\n[yellow]{len(result.errors)} issue(s) recorded during the run.[/]")

    console.print("\n[bold]Reports written[/]")
    for name, path in written.items():
        console.print(f"  {name}: {path}")


__all__ = ["backtest_app"]
