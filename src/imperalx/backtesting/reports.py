"""Backtest report generation (spec §43).

Produces four artefacts from one :class:`~imperalx.backtesting.engine.BacktestResult`:

* ``backtest_report.md`` — the human-readable report
* ``strategy_comparison.csv`` — per-strategy metrics, for a spreadsheet
* ``trades.csv`` — every trade, for independent analysis
* ``strategy_comparison.png`` — equity curve and per-strategy P&L (matplotlib
  only; skipped with a clear note if it is not installed)

Two editorial decisions in how the report is written, both deliberate:

**Caveats go at the top, not in a footnote.**  A reader who stops after the
headline number should already have read what the number does and does not
mean.  When a run used synthetic data, that is the first line of the report.

**In-sample and out-of-sample are shown side by side.**  Never a blended figure.
The gap between them is the most informative number in the whole document, and
presenting a single combined result would bury it.
"""

from __future__ import annotations

import csv
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from imperalx.backtesting.engine import BacktestResult
from imperalx.backtesting.metrics import PerformanceMetrics
from imperalx.logging import get_logger

log = get_logger("backtesting.reports")

SYNTHETIC_WARNING = (
    "**This run used the bundled synthetic market generator, not recorded market "
    "history.** The option prices were produced by a model that shares assumptions "
    "with the system being tested, so these results measure whether the machinery "
    "works end to end — not whether any strategy has edge in real markets. Nothing "
    "here should be quoted as evidence about strategy performance. See "
    "`docs/backtesting.md`."
)


def write_all(
    result: BacktestResult,
    output_dir: str | Path,
    *,
    synthetic: bool = True,
    prefix: str = "",
) -> dict[str, Path]:
    """Write every report artefact. Returns ``{name: path}`` for what was written."""
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    written: dict[str, Path] = {}

    report_path = out / f"{prefix}backtest_report.md"
    report_path.write_text(render_markdown(result, synthetic=synthetic), encoding="utf-8")
    written["report"] = report_path

    comparison_path = out / f"{prefix}strategy_comparison.csv"
    write_strategy_comparison(result, comparison_path)
    written["strategy_comparison"] = comparison_path

    trades_path = out / f"{prefix}trades.csv"
    write_trades(result, trades_path)
    written["trades"] = trades_path

    chart_path = out / f"{prefix}strategy_comparison.png"
    if write_chart(result, chart_path):
        written["chart"] = chart_path

    log.info("reports written", directory=str(out), files=len(written))
    return written


# ---------------------------------------------------------------------------
# Markdown
# ---------------------------------------------------------------------------


def render_markdown(result: BacktestResult, *, synthetic: bool = True) -> str:
    m = result.metrics()
    lines: list[str] = []
    add = lines.append

    add("# ImperalX backtest report")
    add("")
    add(f"_Generated {datetime.now(tz=UTC):%Y-%m-%d %H:%M UTC}_")
    add("")

    if synthetic:
        add("> " + SYNTHETIC_WARNING.replace("\n", "\n> "))
        add("")

    if m.caveats:
        add("## Read this first")
        add("")
        for caveat in m.caveats:
            add(f"- {caveat}")
        add("")

    # ---- setup ----
    add("## Run configuration")
    add("")
    add("| Setting | Value |")
    add("|---|---|")
    add(f"| Environment | `{result.config_env}` |")
    add(f"| Symbols | {', '.join(result.symbols)} |")
    add(f"| Window | {result.start} to {result.end} ({(result.end - result.start).days} days) |")
    add(f"| Trading days simulated | {result.days_simulated} |")
    add(f"| Starting equity | ${result.initial_equity:,.0f} |")
    add(f"| In-sample ends | {result.in_sample_end} |")
    add("")

    # ---- decisions ----
    counts = result.decision_counts()
    total_decisions = sum(counts.values()) or 1
    add("## What the system decided")
    add("")
    add("Every decision the pipeline reached, including the ones that did not trade.")
    add("A high `no_trade` share is the system working as designed, not a failure.")
    add("")
    add("| Outcome | Count | Share |")
    add("|---|---:|---:|")
    for outcome in ("approved", "vetoed", "no_trade", "error", "incomplete"):
        n = counts.get(outcome, 0)
        if n:
            add(f"| `{outcome}` | {n} | {n / total_decisions:.1%} |")
    add("")

    # ---- headline ----
    add("## Performance")
    add("")
    add(_metrics_table(m))
    add("")

    # ---- in vs out of sample ----
    in_s = result.metrics("in_sample")
    out_s = result.metrics("out_of_sample")
    add("### In-sample vs out-of-sample")
    add("")
    add("The gap between these two columns matters more than either number alone.")
    add("")
    add("| Metric | In-sample | Out-of-sample |")
    add("|---|---:|---:|")
    for label, key in (
        ("Trades", "trades"),
        ("Total P&L", "total_pnl"),
        ("Win rate", "win_rate"),
        ("Profit factor", "profit_factor"),
        ("Average trade", "average_trade"),
        ("Worst trade", "worst_trade"),
    ):
        add(f"| {label} | {_fmt(getattr(in_s, key))} | {_fmt(getattr(out_s, key))} |")
    add("")
    add(_degradation_note(in_s, out_s))
    add("")

    # ---- per strategy ----
    by_strategy = result.by_strategy()
    if by_strategy:
        add("## By strategy")
        add("")
        add(
            "| Strategy | Trades | Total P&L | Win rate | Profit factor | Avg win | Avg loss | Worst |"
        )
        add("|---|---:|---:|---:|---:|---:|---:|---:|")
        for name, sm in sorted(by_strategy.items(), key=lambda kv: -kv[1].total_pnl):
            add(
                f"| `{name}` | {sm.trades} | {_fmt(sm.total_pnl)} | {_fmt(sm.win_rate)} | "
                f"{_fmt(sm.profit_factor)} | {_fmt(sm.average_win)} | {_fmt(sm.average_loss)} | "
                f"{_fmt(sm.worst_trade)} |"
            )
        add("")
        thin = [n for n, sm in by_strategy.items() if sm.trades < 20]
        if thin:
            add(
                f"> {', '.join(f'`{n}`' for n in thin)} have fewer than 20 trades each. "
                f"Their win rates and profit factors are not distinguishable from noise."
            )
            add("")

    # ---- regime conditional ----
    add("## Regime-conditional performance")
    add("")
    add(
        "The question ImperalX exists to answer: *which strategy performed best "
        "under which regime?* Sliced by each dimension independently, because the "
        "full four-way label fragments the sample too far to read."
    )
    add("")
    for dimension, buckets in result.by_regime_dimension().items():
        if not buckets:
            continue
        add(f"### {dimension.replace('_', ' ').title()}")
        add("")
        add("| Bucket | Trades | Total P&L | Win rate | Avg trade |")
        add("|---|---:|---:|---:|---:|")
        for bucket, stats in buckets.items():
            add(
                f"| `{bucket}` | {stats['trades']} | {_fmt(stats['total_pnl'])} | "
                f"{_fmt(stats['win_rate'])} | {_fmt(stats['average_trade'])} |"
            )
        add("")

    # ---- costs ----
    add("## Friction")
    add("")
    add(
        "Fees and crossed spreads, which is where most backtested options edge "
        "goes when it meets a real market."
    )
    add("")
    add("| Item | Amount |")
    add("|---|---:|")
    add(f"| Commissions and fees | ${result.total_fees:,.2f} |")
    add(f"| Spread crossed (slippage) | ${result.total_slippage:,.2f} |")
    add(f"| Total friction | ${result.total_fees + result.total_slippage:,.2f} |")
    gross = m.total_pnl + result.total_fees + result.total_slippage
    add(f"| P&L before friction | ${gross:,.2f} |")
    add(f"| P&L after friction | ${m.total_pnl:,.2f} |")
    if abs(gross) > 1e-6:
        add(
            f"| Friction as a share of gross P&L | {(result.total_fees + result.total_slippage) / abs(gross):.1%} |"
        )
    add("")

    # ---- errors ----
    if result.errors:
        add("## Errors and data gaps")
        add("")
        add(f"{len(result.errors)} issue(s) were recorded during the run. First 10:")
        add("")
        for err in result.errors[:10]:
            add(f"- `{err}`")
        add("")

    add("## Limitations of this run")
    add("")
    for line in _limitations(result, synthetic):
        add(f"- {line}")
    add("")

    return "\n".join(lines)


def _metrics_table(m: PerformanceMetrics) -> str:
    rows = [
        ("Trades", m.trades),
        ("Wins / losses", f"{m.wins} / {m.losses}"),
        ("Total P&L", _fmt(m.total_pnl)),
        ("Total return", _fmt(m.total_return, pct=True)),
        ("Annualised return", _fmt(m.annualized_return, pct=True)),
        ("Win rate", _fmt(m.win_rate, pct=True)),
        ("Average trade", _fmt(m.average_trade)),
        ("Average win", _fmt(m.average_win)),
        ("Average loss", _fmt(m.average_loss)),
        ("Profit factor", _fmt(m.profit_factor)),
        ("Max drawdown", _fmt(m.max_drawdown, pct=True)),
        ("Max drawdown ($)", _fmt(m.max_drawdown_dollars)),
        ("Sharpe-like*", _fmt(m.sharpe_like)),
        ("Sortino-like*", _fmt(m.sortino_like)),
        ("Calmar-like*", _fmt(m.calmar_like)),
        ("Best trade", _fmt(m.best_trade)),
        ("Worst trade", _fmt(m.worst_trade)),
        ("Tail loss (worst 5%)", _fmt(m.tail_loss_p95)),
        ("Average holding days", _fmt(m.average_holding_days)),
        ("Average exposure", _fmt(m.exposure_pct, pct=True)),
    ]
    lines = ["| Metric | Value |", "|---|---:|"]
    lines += [f"| {label} | {value} |" for label, value in rows]
    lines.append("")
    lines.append(
        "\\* These are computed like Sharpe/Sortino/Calmar but are **not** those "
        "ratios: options returns are strongly skewed by construction and the sample "
        "here is far too small to estimate a standard deviation reliably. They are "
        "included because they are comparable *between strategies in this run*, and "
        "for no other purpose."
    )
    return "\n".join(lines)


def _degradation_note(in_s: PerformanceMetrics, out_s: PerformanceMetrics) -> str:
    if out_s.trades == 0:
        return "> No out-of-sample trades were taken, so there is nothing to validate against."
    if in_s.trades == 0:
        return "> No in-sample trades were taken."
    if in_s.win_rate is None or out_s.win_rate is None:
        return "> Not enough trades in one period to compare win rates."
    delta = out_s.win_rate - in_s.win_rate
    if delta < -0.15:
        return (
            f"> **Out-of-sample win rate is {abs(delta):.0%} lower than in-sample.** "
            f"That is the signature of overfitting, and it is the result that should "
            f"drive the next research decision."
        )
    if delta > 0.15:
        return (
            "> Out-of-sample outperformed in-sample by a wide margin. With this "
            "sample size that is more likely to be noise or a regime difference "
            "between the two periods than a real effect."
        )
    return "> In-sample and out-of-sample are broadly consistent, which is what you want to see."


def _limitations(result: BacktestResult, synthetic: bool) -> list[str]:
    out: list[str] = []
    if synthetic:
        out.append("Synthetic option prices. This measures the machinery, not market edge.")
    out.append(
        "Fills assume a fixed fraction of the spread is crossed and that quotes do "
        "not move between decision and execution. Real fills are worse."
    )
    out.append(
        "Expiring positions settle at intrinsic value with no assignment fee and no "
        "resulting share position — realistic for cash-settled index options, "
        "optimistic for equity options."
    )
    out.append(
        "No modelling of market impact, partial fills, queue position, halts, or an "
        "exchange rejecting a spread order."
    )
    out.append(
        "Early assignment on short legs is not modelled at all; American-style "
        "options can be assigned before expiration."
    )
    out.append(
        f"A single {(result.end - result.start).days}-day window over "
        f"{len(result.symbols)} symbols. Rolling walk-forward windows would be a "
        f"stronger test — see `walk_forward_windows` in the engine."
    )
    return out


def _fmt(value: Any, pct: bool = False) -> str:
    if value is None:
        return "—"
    if isinstance(value, int):
        return str(value)
    if isinstance(value, float):
        if pct:
            return f"{value:.2%}"
        if abs(value) >= 100:
            return f"{value:,.2f}"
        return f"{value:.4f}" if abs(value) < 1 else f"{value:.2f}"
    return str(value)


# ---------------------------------------------------------------------------
# CSV
# ---------------------------------------------------------------------------


def write_strategy_comparison(result: BacktestResult, path: str | Path) -> Path:
    path = Path(path)
    rows: list[dict[str, Any]] = []
    for name, m in sorted(result.by_strategy().items()):
        row = {"strategy": name}
        row.update(m.to_dict())
        row.pop("caveats", None)
        rows.append(row)
    overall = {"strategy": "ALL"}
    overall.update(result.metrics().to_dict())
    overall.pop("caveats", None)
    rows.append(overall)

    if not rows:
        path.write_text("strategy\n", encoding="utf-8")
        return path
    with path.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    return path


def write_trades(result: BacktestResult, path: str | Path) -> Path:
    path = Path(path)
    rows = [t.to_dict() for t in result.trades]
    if not rows:
        path.write_text("position_id\n", encoding="utf-8")
        return path
    with path.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    return path


# ---------------------------------------------------------------------------
# Chart
# ---------------------------------------------------------------------------


def write_chart(result: BacktestResult, path: str | Path) -> bool:
    """Equity curve plus per-strategy P&L. Returns False if matplotlib is absent."""
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        log.info("matplotlib not installed; skipping chart")
        return False

    curve = result.portfolio.equity_curve
    if not curve:
        return False

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(11, 8), height_ratios=[2, 1])

    times = [p.timestamp for p in curve]
    equity = [p.equity for p in curve]
    ax1.plot(times, equity, linewidth=1.6, color="#2563eb", label="equity")
    ax1.axhline(
        result.initial_equity, color="#94a3b8", linestyle="--", linewidth=1, label="starting equity"
    )
    if result.in_sample_end is not None:
        split = datetime.combine(result.in_sample_end, datetime.min.time(), tzinfo=UTC)
        ax1.axvline(
            split, color="#f59e0b", linestyle=":", linewidth=1.5, label="out-of-sample begins"
        )
    ax1.set_title(f"ImperalX equity curve — {', '.join(result.symbols)}")
    ax1.set_ylabel("Equity ($)")
    ax1.legend(loc="upper left", fontsize=9)
    ax1.grid(alpha=0.25)

    by_strategy = result.by_strategy()
    if by_strategy:
        names = list(by_strategy)
        pnls = [by_strategy[n].total_pnl for n in names]
        colors = ["#16a34a" if p >= 0 else "#dc2626" for p in pnls]
        ax2.bar(names, pnls, color=colors)
        ax2.axhline(0, color="#334155", linewidth=1)
        ax2.set_ylabel("Total P&L ($)")
        ax2.set_title("P&L by strategy")
        ax2.tick_params(axis="x", rotation=20, labelsize=9)
        ax2.grid(alpha=0.25, axis="y")

    fig.tight_layout()
    fig.savefig(Path(path), dpi=130)
    plt.close(fig)
    return True


__all__ = [
    "SYNTHETIC_WARNING",
    "render_markdown",
    "write_all",
    "write_chart",
    "write_strategy_comparison",
    "write_trades",
]
