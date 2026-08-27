"""The ImperalX command-line interface (spec §36).

Design goal: a teammate clones the repo, runs ``imperalx doctor``, and knows
exactly what works and what is missing before they run anything else.

Every command that could reach a broker calls
:func:`~imperalx.config.enforce_paper_mode` first. There is no ``--live`` flag
to forget to omit, because there is no live path.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any, cast

import typer
from rich.console import Console
from rich.table import Table

from imperalx import __version__
from imperalx.config import AppConfig, get_secrets, load_config
from imperalx.errors import ImperalXError
from imperalx.logging import configure_logging

console = Console(stderr=False)
err_console = Console(stderr=True)

app = typer.Typer(
    name="imperalx",
    help=(
        "ImperalX — regime-aware, risk-gated options research and paper trading.\n\n"
        "PAPER TRADING ONLY. Live trading is not implemented."
    ),
    no_args_is_help=True,
    add_completion=False,
)


# ---------------------------------------------------------------------------
# Shared helpers
# ---------------------------------------------------------------------------


def load(env: str, log_level: str = "INFO") -> AppConfig:
    """Load config and configure logging, failing loudly on a bad config."""
    try:
        config = load_config(env)
    except ImperalXError as exc:
        err_console.print(f"[bold red]Configuration error:[/] {exc}")
        raise typer.Exit(code=2) from exc
    configure_logging(log_level, config.logging.format, force=True)
    return config


def emit(payload: Any, as_json: bool) -> None:
    if as_json:
        console.print_json(json.dumps(payload, default=str))


def fail(message: str, code: int = 1) -> None:
    err_console.print(f"[bold red]Error:[/] {message}")
    raise typer.Exit(code=code)


def _status(ok: bool | None) -> str:
    if ok is None:
        return "[yellow]SKIP[/]"
    return "[green]PASS[/]" if ok else "[red]FAIL[/]"


# ---------------------------------------------------------------------------
# Top-level commands
# ---------------------------------------------------------------------------


@app.command()
def version() -> None:
    """Print the ImperalX version."""
    console.print(f"ImperalX {__version__}")


@app.command()
def doctor(
    env: str = typer.Option("default", "--env", "-e", help="Configuration environment."),
    as_json: bool = typer.Option(False, "--json", help="Emit JSON instead of a table."),
) -> None:
    """Check that this machine can run ImperalX (spec §37).

    Reports every prerequisite as PASS / FAIL / SKIP. Missing optional pieces
    are SKIP, not FAIL — the quant core and the backtester run with no
    credentials at all.
    """
    from imperalx.cli.diagnostics import run_doctor

    results = run_doctor(env)
    if as_json:
        emit(results, True)
        raise typer.Exit(code=0 if results["ok"] else 1)

    table = Table(title=f"ImperalX doctor — env '{env}'", show_lines=False)
    table.add_column("Check", style="bold")
    table.add_column("Status", justify="center")
    table.add_column("Detail", overflow="fold")
    for check in results["checks"]:
        table.add_row(check["name"], _status(check["ok"]), check["detail"])
    console.print(table)

    if results["ok"]:
        console.print("\n[green]Ready.[/] Try: [bold]imperalx strategy list[/]")
    else:
        console.print("\n[yellow]Some checks failed.[/] See the detail column above.")
    raise typer.Exit(code=0 if results["ok"] else 1)


@app.command()
def dashboard(
    env: str = typer.Option("paper", "--env", "-e"),
    port: int = typer.Option(8501, "--port", "-p"),
) -> None:
    """Launch the Streamlit dashboard."""
    import subprocess

    app_path = Path(__file__).resolve().parents[3] / "dashboard" / "app.py"
    if not app_path.exists():
        fail(f"dashboard not found at {app_path}")
    console.print(f"Starting dashboard on http://localhost:{port} (env={env})")
    try:
        subprocess.run(  # noqa: S603 - fixed args
            [
                sys.executable,
                "-m",
                "streamlit",
                "run",
                str(app_path),
                "--server.port",
                str(port),
                "--",
                "--env",
                env,
            ],
            check=False,
        )
    except FileNotFoundError:
        fail("streamlit is not installed. Install with: pip install 'imperalx[dashboard]'")


# ---------------------------------------------------------------------------
# config
# ---------------------------------------------------------------------------

config_app = typer.Typer(help="Inspect and validate configuration.", no_args_is_help=True)
app.add_typer(config_app, name="config")


@config_app.command("check")
def config_check(
    env: str = typer.Option("default", "--env", "-e"),
    as_json: bool = typer.Option(False, "--json"),
) -> None:
    """Validate a configuration environment and show the effective values."""
    config = load(env)
    secrets = get_secrets()
    payload = {
        "env": config.env,
        "valid": True,
        "execution": config.execution.model_dump(),
        "risk": {
            "max_risk_per_trade": config.risk.max_risk_per_trade,
            "max_portfolio_exposure": config.risk.max_portfolio_exposure,
            "max_drawdown": config.risk.max_drawdown,
            "min_strategy_score": config.risk.quality.min_strategy_score,
        },
        "scoring_weights": config.scoring.weights.as_dict(),
        "strategies_enabled": sorted(config.enabled_strategies()),
        "data_provider": config.data.provider,
        "secrets": secrets.masked(),
    }
    if as_json:
        emit(payload, True)
        return

    console.print(f"[green]Configuration for '{env}' is valid.[/]\n")
    table = Table(show_header=True)
    table.add_column("Setting", style="bold")
    table.add_column("Value")
    table.add_row("execution.mode", config.execution.mode)
    table.add_row("execution.provider", config.execution.provider)
    table.add_row("data.provider", config.data.provider)
    table.add_row("risk.max_risk_per_trade", f"{config.risk.max_risk_per_trade:.2%}")
    table.add_row("risk.max_portfolio_exposure", f"{config.risk.max_portfolio_exposure:.2%}")
    table.add_row("risk.max_drawdown", f"{config.risk.max_drawdown:.2%}")
    table.add_row("scoring.min_strategy_score", f"{config.scoring.min_strategy_score:.2f}")
    table.add_row("strategies enabled", ", ".join(sorted(config.enabled_strategies())))
    console.print(table)


@config_app.command("show")
def config_show(
    env: str = typer.Option("default", "--env", "-e"),
    section: str = typer.Option("", "--section", "-s", help="Show only one section."),
) -> None:
    """Print the fully-merged effective configuration as JSON."""
    config = load(env)
    data = config.model_dump(mode="json")
    if section:
        if section not in data:
            fail(f"unknown section '{section}'. Available: {', '.join(sorted(data))}")
        data = {section: data[section]}
    console.print_json(json.dumps(data, default=str))


# ---------------------------------------------------------------------------
# strategy
# ---------------------------------------------------------------------------

strategy_app = typer.Typer(help="Inspect and evaluate strategy plugins.", no_args_is_help=True)
app.add_typer(strategy_app, name="strategy")


@strategy_app.command("list")
def strategy_list(
    env: str = typer.Option("default", "--env", "-e"),
    as_json: bool = typer.Option(False, "--json"),
) -> None:
    """List registered strategies, including any that failed to load."""
    from imperalx.strategies.registry import load_from_config

    config = load(env, "WARNING")
    registry = load_from_config(config, strict=False)
    rows = registry.describe()

    if as_json:
        emit(rows, True)
        return

    table = Table(title="Strategy registry")
    table.add_column("Key", style="bold")
    table.add_column("Direction")
    table.add_column("Status")
    table.add_column("Regimes", overflow="fold")
    table.add_column("Thesis", overflow="fold", max_width=52)
    for row in rows:
        if row.get("status") == "FAILED":
            table.add_row(str(row["key"]), "—", "[red]FAILED[/]", "—", str(row.get("error", "")))
            continue
        regimes = cast("dict[str, list[str]]", row["regimes"])
        summary = " / ".join(f"{k}={','.join(v) or 'any'}" for k, v in regimes.items())
        table.add_row(
            str(row["key"]), str(row["direction"]), "[green]loaded[/]", summary, str(row["thesis"])
        )
    console.print(table)
    if registry.failures:
        console.print(f"\n[red]{len(registry.failures)} strategy(ies) failed to load.[/]")
        raise typer.Exit(code=1)


@strategy_app.command("evaluate")
def strategy_evaluate(
    symbol: str = typer.Option(..., "--symbol", "-s", help="Underlying to evaluate."),
    env: str = typer.Option("default", "--env", "-e"),
    asof: str = typer.Option("", "--asof", help="ISO date; defaults to the latest available."),
    as_json: bool = typer.Option(False, "--json"),
    show_reasoning: bool = typer.Option(False, "--why", help="Print the full decision trace."),
) -> None:
    """Run the full pipeline for one symbol and show every candidate.

    This is the command that demonstrates the whole thesis end to end: regime,
    volatility, candidates, scores, selection or NO_TRADE, and the risk verdict.
    """
    from imperalx.cli.research import evaluate_symbol

    config = load(env, "WARNING")
    try:
        result = evaluate_symbol(config, symbol, asof)
    except ImperalXError as exc:
        fail(str(exc))
        return

    if as_json:
        emit(result["payload"], True)
        return
    _render_evaluation(result, show_reasoning)


def _render_evaluation(result: dict[str, Any], show_reasoning: bool) -> None:
    run = result["run"]
    ms = run.market_state

    if ms is not None:
        console.print(f"\n[bold]{ms.symbol}[/] @ {ms.underlying_price:,.2f} — {ms.asof:%Y-%m-%d}")
        console.print(
            f"  Regime:     [cyan]{ms.regime.label}[/] (confidence {ms.regime.confidence:.2f})"
        )
        vol = ms.volatility
        console.print(
            f"  Volatility: RV {_pct(vol.realized_volatility)}  IV {_pct(vol.implied_volatility)}  "
            f"IV/RV {_num(vol.iv_rv_ratio)}  expected move {_pct(vol.expected_move_pct)}"
        )
        console.print(f"  Structure:  term {vol.term_structure_state}, skew {vol.skew_state}")
        if ms.event:
            console.print(
                f"  Event:      {ms.event.event_type} on {ms.event.event_timestamp:%Y-%m-%d} "
                f"(importance {ms.event.importance:.2f})"
            )
        if show_reasoning:
            for line in ms.regime.rationale:
                console.print(f"    · {line}")

    if run.candidates:
        table = Table(title=f"Candidates ({len(run.candidates)})")
        for column, justify in (
            ("Strategy", "left"),
            ("Score", "right"),
            ("Conf", "right"),
            ("Edge", "right"),
            ("Max loss", "right"),
            ("R:R", "right"),
            ("Move req", "right"),
            ("Liq", "right"),
            ("Legs", "right"),
        ):
            table.add_column(column, justify=justify)  # type: ignore[arg-type]
        for c in run.candidates[:12]:
            table.add_row(
                c.strategy,
                f"{c.score:.3f}",
                f"{c.confidence:.2f}",
                f"{c.expected_edge:+.3%}",
                f"{c.max_loss:,.0f}",
                "∞" if c.reward_to_risk == float("inf") else f"{c.reward_to_risk:.2f}",
                _pct(c.required_move_pct),
                f"{c.liquidity_score:.2f}",
                str(c.leg_count),
            )
        console.print(table)
    else:
        console.print("\n[yellow]No candidates were generated.[/]")

    selection = run.selection
    if selection is not None:
        if selection.is_trade and selection.selected is not None:
            console.print(f"\n[bold green]SELECTED[/] {selection.selected.strategy}")
            console.print(f"  {selection.selected.describe()}")
        else:
            console.print("\n[bold yellow]NO_TRADE[/]")
        for reason in selection.reasons[: (None if show_reasoning else 4)]:
            console.print(f"  · {reason}")

    decision = run.risk_decision
    if decision is not None:
        colour = "green" if decision.approved else "red"
        console.print(
            f"\n[bold {colour}]RISK GATE: {'APPROVED' if decision.approved else 'REJECTED'}[/]"
        )
        for line in decision.explain().splitlines()[1:]:
            console.print(f"  {line.strip()}")
        if show_reasoning:
            failed = [c for c in decision.checks if not c.passed]
            if failed:
                console.print("\n  [dim]Failed checks:[/]")
                for check in failed:
                    console.print(f"    · [{check.severity}] {check.name}: {check.message}")

    if run.errors:
        console.print(f"\n[yellow]{len(run.errors)} issue(s) during the run:[/]")
        for e in run.errors[:5]:
            console.print(f"  · {e}")


def _pct(v: float | None) -> str:
    return "—" if v is None else f"{v:.2%}"


def _num(v: float | None) -> str:
    return "—" if v is None else f"{v:.2f}"


# ---------------------------------------------------------------------------
# risk
# ---------------------------------------------------------------------------

risk_app = typer.Typer(help="Inspect the risk engine.", no_args_is_help=True)
app.add_typer(risk_app, name="risk")


@risk_app.command("check")
def risk_check(
    env: str = typer.Option("default", "--env", "-e"),
    as_json: bool = typer.Option(False, "--json"),
) -> None:
    """Show every risk limit currently in force."""
    from imperalx.risk.engine import RiskEngine

    config = load(env, "WARNING")
    limits = RiskEngine(config).describe_limits()
    if as_json:
        emit(limits, True)
        return

    for group, values in limits.items():
        table = Table(title=group.replace("_", " ").title())
        table.add_column("Limit", style="bold")
        table.add_column("Value", justify="right")
        for key, value in values.items():
            if isinstance(value, list):
                for rung in value:
                    table.add_row(
                        f"{key} @ {rung['threshold']:.0%}",
                        f"size x{rung['size_multiplier']:.2f}",
                    )
            elif isinstance(value, dict):
                for sub, sub_value in value.items():
                    table.add_row(f"{key}.{sub}", str(sub_value))
            else:
                table.add_row(key, str(value))
        console.print(table)
    console.print(
        "\n[dim]The risk engine holds veto authority. No LLM, agent, dashboard control "
        "or config flag can override a rejection.[/]"
    )


# ---------------------------------------------------------------------------
# data / research / backtest / alpaca / paper  (delegated)
# ---------------------------------------------------------------------------

from imperalx.cli.backtest import backtest_app  # noqa: E402
from imperalx.cli.diagnostics import alpaca_app, data_app  # noqa: E402
from imperalx.cli.paper_trade import paper_app  # noqa: E402
from imperalx.cli.research import research_app  # noqa: E402

app.add_typer(data_app, name="data")
app.add_typer(alpaca_app, name="alpaca")
app.add_typer(research_app, name="research")
app.add_typer(paper_app, name="paper")
app.command("backtest")(backtest_app)


def main() -> None:  # pragma: no cover - entry point
    app()


if __name__ == "__main__":  # pragma: no cover
    main()
