"""Research commands: single-symbol evaluation, universe scans, statistics."""

from __future__ import annotations

import json
from datetime import UTC, datetime
from typing import Any

import typer
from rich.console import Console
from rich.table import Table

from imperalx.config import AppConfig, get_secrets, load_config
from imperalx.data.base import build_provider
from imperalx.data.feature_store import FeatureStore
from imperalx.data.schemas import PortfolioState
from imperalx.errors import ImperalXError
from imperalx.logging import AuditLog, configure_logging
from imperalx.pipeline import ResearchPipeline

console = Console()
err_console = Console(stderr=True)

research_app = typer.Typer(help="Run research over the universe.", no_args_is_help=True)


def _asof(value: str) -> datetime:
    if not value:
        return datetime.now(tz=UTC).replace(hour=16, minute=0, second=0, microsecond=0)
    parsed = datetime.fromisoformat(value)
    if parsed.tzinfo is None:
        parsed = parsed.replace(hour=16, tzinfo=UTC)
    return parsed


def evaluate_symbol(
    config: AppConfig, symbol: str, asof: str = "", equity: float = 100_000.0
) -> dict[str, Any]:
    """Run the pipeline once. Shared by ``strategy evaluate`` and ``research scan``."""
    provider = build_provider(config, get_secrets())
    store = FeatureStore(config.runtime.feature_store)
    audit = AuditLog(config.logging.audit_log)
    pipeline = ResearchPipeline(config, provider, feature_store=store, audit=audit)

    when = _asof(asof)
    portfolio = PortfolioState(
        asof=when, equity=equity, cash=equity, peak_equity=equity, start_of_day_equity=equity
    )
    run = pipeline.run(symbol.upper(), when, portfolio)

    payload = run.summary()
    payload["candidates"] = [c.to_audit() for c in run.candidates]
    if run.selection is not None:
        payload["selection"] = run.selection.to_audit()
    if run.risk_decision is not None:
        payload["risk"] = run.risk_decision.to_audit()
    if run.market_state is not None:
        payload["market_state"] = run.market_state.summary()
    return {"run": run, "payload": payload}


@research_app.command("scan")
def research_scan(
    env: str = typer.Option("default", "--env", "-e"),
    symbols: str = typer.Option(
        "", "--symbols", help="Comma-separated; defaults to the configured universe."
    ),
    asof: str = typer.Option("", "--asof"),
    as_json: bool = typer.Option(False, "--json"),
) -> None:
    """Scan the universe and report what the system would do for each symbol."""
    config = load_config(env)
    configure_logging("WARNING", force=True)
    universe = [s.strip().upper() for s in symbols.split(",") if s.strip()] or list(
        config.universe.symbols
    )

    rows: list[dict[str, Any]] = []
    for symbol in universe:
        try:
            result = evaluate_symbol(config, symbol, asof)
        except ImperalXError as exc:
            rows.append({"symbol": symbol, "outcome": "error", "detail": str(exc)})
            continue
        run = result["run"]
        selected = run.selection.selected if (run.selection and run.selection.selected) else None
        rows.append(
            {
                "symbol": symbol,
                "outcome": run.outcome,
                "regime": run.market_state.regime.label if run.market_state else "—",
                "candidates": len(run.candidates),
                "strategy": selected.strategy if selected else "—",
                "score": round(selected.score, 3) if selected else None,
                "size": run.approved.contracts if run.approved else 0,
                "detail": (
                    run.risk_decision.reasons[0]
                    if run.risk_decision
                    else (run.selection.reasons[0] if run.selection else "")
                ),
            }
        )

    if as_json:
        console.print_json(json.dumps(rows, default=str))
        return

    table = Table(title=f"Universe scan ({len(rows)} symbols)")
    for col in ("Symbol", "Outcome", "Regime", "Cands", "Strategy", "Score", "Size", "Reason"):
        table.add_column(col, overflow="fold")
    colours = {"approved": "green", "vetoed": "red", "no_trade": "yellow", "error": "magenta"}
    for row in rows:
        colour = colours.get(str(row["outcome"]), "white")
        table.add_row(
            str(row["symbol"]),
            f"[{colour}]{row['outcome']}[/]",
            str(row.get("regime", "—")),
            str(row.get("candidates", 0)),
            str(row.get("strategy", "—")),
            "—" if row.get("score") is None else f"{row['score']:.3f}",
            str(row.get("size", 0)),
            str(row.get("detail", ""))[:60],
        )
    console.print(table)

    counts: dict[str, int] = {}
    for row in rows:
        counts[str(row["outcome"])] = counts.get(str(row["outcome"]), 0) + 1
    console.print(f"\n{counts}")
    console.print(
        "[dim]NO_TRADE and vetoed are working outcomes, not failures — see docs/risk_management.md[/]"
    )


@research_app.command("stats")
def research_stats(
    env: str = typer.Option("default", "--env", "-e"),
    as_json: bool = typer.Option(False, "--json"),
) -> None:
    """Aggregate statistics from the trade journal."""
    from imperalx.feedback.statistics import by_strategy_and_regime

    config = load_config(env)
    configure_logging("WARNING", force=True)
    store = FeatureStore(config.runtime.feature_store)
    strategies = sorted(config.enabled_strategies())
    stats = by_strategy_and_regime(store, strategies)

    if as_json:
        console.print_json(json.dumps(stats, default=str))
        return

    table = Table(title="Strategy performance (from the trade journal)")
    for col in ("Strategy", "Trades", "Win rate", "Avg P&L", "Profit factor", "Reliable?"):
        table.add_column(col, justify="right" if col != "Strategy" else "left")
    for name, data in stats.items():
        o = data["overall"]
        table.add_row(
            name,
            str(o["trades"]),
            f"{o['win_rate']:.1%}" if o["trades"] else "—",
            f"{o['avg_pnl']:,.2f}" if o["trades"] else "—",
            f"{o['profit_factor']:.2f}" if o["trades"] and o["gross_loss"] else "—",
            "[green]yes[/]" if data["reliable"] else f"[yellow]{data['note']}[/]",
        )
    console.print(table)


@research_app.command("recommend")
def research_recommend(env: str = typer.Option("default", "--env", "-e")) -> None:
    """Advisory recommendations from the feedback layer. Applies nothing."""
    from imperalx.feedback.evaluator import PerformanceEvaluator

    config = load_config(env)
    configure_logging("WARNING", force=True)
    store = FeatureStore(config.runtime.feature_store)
    evaluator = PerformanceEvaluator(store)
    recommendations = evaluator.evaluate(sorted(config.enabled_strategies()))
    console.print(evaluator.render(recommendations))


__all__ = ["evaluate_symbol", "research_app"]
