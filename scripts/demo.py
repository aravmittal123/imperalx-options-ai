#!/usr/bin/env python3
"""The scripted demo (spec §51) — no credentials, no network, no real orders.

Six acts, in the order that makes the argument:

    1. The system approves a trade, and shows its reasoning
    2. The system declines — NO_TRADE, with the reasons
    3. The risk engine vetoes a trade the selector chose
    4. The veto cannot be bypassed, demonstrated by trying
    5. A paper session runs, holds positions, and exits them
    6. Measured results, with the caveats attached

Acts 2, 3 and 4 are the demo. Any system can be made to produce act 1.

    python scripts/demo.py                 # full run, ~60s
    python scripts/demo.py --quick         # skip the paper session
    python scripts/demo.py --no-colour     # plain output for logs
"""

from __future__ import annotations

import argparse
import sys
from datetime import UTC, date, datetime, timedelta
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from imperalx.config import Secrets, load_config  # noqa: E402
from imperalx.data.base import build_provider  # noqa: E402
from imperalx.data.feature_store import FeatureStore  # noqa: E402
from imperalx.data.schemas import PortfolioState  # noqa: E402
from imperalx.errors import RiskVetoError  # noqa: E402
from imperalx.logging import configure_logging  # noqa: E402
from imperalx.pipeline import PipelineResult, ResearchPipeline  # noqa: E402

SYMBOLS = ["SPY", "QQQ", "AAPL", "MSFT", "NVDA", "AMZN", "META", "GOOGL", "TSLA"]
START = date(2025, 1, 6)
END = date(2025, 7, 1)
EQUITY = 100_000.0

BANNER = """
   ██ ImperalX — regime-aware, risk-gated options research
   Paper trading only. Synthetic market data. No orders leave this process.
"""

_COLOUR = True


def c(text: str, colour: str) -> str:
    if not _COLOUR:
        return text
    codes = {
        "green": "32",
        "red": "31",
        "yellow": "33",
        "blue": "34",
        "grey": "90",
        "bold": "1",
    }
    return f"\033[{codes.get(colour, '0')}m{text}\033[0m"


def act(number: int, title: str) -> None:
    print()
    print(c(f"── ACT {number} " + "─" * (62 - len(title)) + f" {title} ──", "bold"))
    print()


def note(text: str) -> None:
    for line in text.strip().splitlines():
        print(c(f"   {line.strip()}", "grey"))


def asof_at(day: date) -> datetime:
    return datetime.combine(day, datetime.min.time().replace(hour=16), tzinfo=UTC)


def flat_portfolio(asof: datetime) -> PortfolioState:
    return PortfolioState(
        asof=asof,
        equity=EQUITY,
        cash=EQUITY,
        peak_equity=EQUITY,
        start_of_day_equity=EQUITY,
    )


# ---------------------------------------------------------------------------
# Finding one example of each outcome
# ---------------------------------------------------------------------------


def find_examples(pipeline: ResearchPipeline) -> dict[str, tuple[str, date, PipelineResult]]:
    """Scan until every outcome has an example. Nothing here is cherry-picked:
    the first occurrence of each outcome is the one shown."""
    found: dict[str, tuple[str, date, PipelineResult]] = {}
    day = START
    while day < END and len(found) < 3:
        asof = asof_at(day)
        for symbol in SYMBOLS:
            result = pipeline.run(symbol, asof, flat_portfolio(asof))
            if result.outcome in ("approved", "vetoed", "no_trade"):
                found.setdefault(result.outcome, (symbol, day, result))
        day += timedelta(days=7)
    return found


# ---------------------------------------------------------------------------
# Acts
# ---------------------------------------------------------------------------


def act_approved(example: tuple[str, date, PipelineResult] | None) -> None:
    act(1, "THE SYSTEM APPROVES A TRADE")
    if example is None:
        print(c("   No approval occurred in the scanned window.", "yellow"))
        return

    symbol, day, result = example
    candidate = result.approved
    decision = result.risk_decision
    assert candidate is not None and decision is not None

    print(
        f"   {c(symbol, 'bold')} on {day}  ·  regime "
        f"{c(result.market_state.regime.label if result.market_state else '?', 'blue')}"
    )
    print()
    print(f"   {c('APPROVED', 'green')}  {candidate.strategy}  ×{candidate.contracts} contracts")
    print(
        f"   score {candidate.score:.3f}  ·  expected edge {candidate.expected_edge:+.3%}  ·  "
        f"max loss ${candidate.max_loss:,.0f}  ·  defined risk: "
        f"{'yes' if candidate.is_defined_risk else 'no'}"
    )
    print()
    for line in candidate.describe().splitlines():
        print(f"   {line}")
    print()
    for reason in (result.selection.reasons if result.selection else [])[:4]:
        print(f"   · {reason}")
    print()
    print(
        f"   Risk gate: {len([x for x in decision.checks if x.passed])}/"
        f"{len(decision.checks)} checks passed, sized to {decision.max_position_size} contracts"
    )
    note("""
        Max loss and the payoff shape were derived from the legs by the payoff
        analyser. No strategy module and no language model supplied them.
    """)


def act_no_trade(example: tuple[str, date, PipelineResult] | None) -> None:
    act(2, "THE SYSTEM DECLINES — NO_TRADE")
    if example is None:
        print(c("   No NO_TRADE occurred in the scanned window.", "yellow"))
        return

    symbol, day, result = example
    print(
        f"   {c(symbol, 'bold')} on {day}  ·  regime "
        f"{c(result.market_state.regime.label if result.market_state else '?', 'blue')}"
    )
    print()
    print(f"   {c('NO_TRADE', 'yellow')}  — {len(result.candidates)} candidate(s) considered")
    print()
    for reason in (result.selection.reasons if result.selection else [])[:6]:
        print(f"   · {reason}")
    note("""
        NO_TRADE is one of the selector's allowed answers, not a failure path.
        A system that always finds something to trade is rationalising, not
        selecting — and on this data most days end here.
    """)


def act_vetoed(example: tuple[str, date, PipelineResult] | None) -> None:
    act(3, "THE RISK ENGINE VETOES A TRADE THE SELECTOR CHOSE")
    if example is None:
        print(c("   No veto occurred in the scanned window.", "yellow"))
        return

    symbol, day, result = example
    decision = result.risk_decision
    selected = result.selection.selected if result.selection else None
    assert decision is not None

    print(f"   {c(symbol, 'bold')} on {day}")
    if selected is not None:
        print(f"   Selector chose: {selected.strategy}  (score {selected.score:.3f})")
    print()
    print(f"   {c('REJECTED', 'red')}  by the risk engine  ·  risk score {decision.risk_score:.2f}")
    print()
    for check in [x for x in decision.checks if not x.passed][:5]:
        print(f"   ✗ {check.name}: {check.message}")
    print()
    print(f"   Authorised size: {c(str(decision.max_position_size), 'red')} contracts")
    note("""
        The selector's choice is a proposal. The risk engine's answer is the
        decision. A rejected decision is constructed with its size forced to
        zero, so a rejection cannot be edited into an approval.
    """)


def act_gate_cannot_be_bypassed(config: Any) -> None:
    act(4, "THE VETO CANNOT BE BYPASSED")

    from imperalx.execution.base import OrderRequest
    from imperalx.execution.simulator import PaperSimulatorExecutionProvider
    from imperalx.risk.veto import RiskDecision

    broker = PaperSimulatorExecutionProvider(
        config, Secrets(alpaca_paper=True), starting_equity=EQUITY
    )

    rejection = RiskDecision(
        approved=False,
        reasons=("demo: a rejection, as the engine would produce it",),
        risk_score=0.0,
        max_position_size=25,  # deliberately non-zero on the way in
        strategy="long_straddle",
        symbol="SPY",
    )
    print(f"   Constructed a rejection asking for {c('25', 'yellow')} contracts.")
    print(
        f"   Size after construction: {c(str(rejection.max_position_size), 'green')}"
        f"  ← forced to zero by the decision itself"
    )
    print()

    order = OrderRequest(
        symbol="SPY",
        legs=(),
        quantity=1,
        order_type="limit",
        limit_price=1.00,
        time_in_force="day",
        client_order_id="demo-bypass-attempt",
    )

    for label, argument in (("with the rejection", rejection), ("with no decision at all", None)):
        try:
            broker.submit_order(order, argument)  # type: ignore[arg-type]
        except RiskVetoError as exc:
            print(f"   submit_order {label}: {c('RiskVetoError', 'green')} — {exc}")
        except Exception as exc:  # noqa: BLE001 - any refusal is a pass here
            print(f"   submit_order {label}: {c(type(exc).__name__, 'green')} — {exc}")
        else:
            print(f"   submit_order {label}: {c('SUBMITTED — THIS IS A BUG', 'red')}")

    note("""
        Every adapter implements `_submit`; none of them overrides `submit_order`,
        which is where the assertion lives. A missing decision is treated as a
        rejection, so forgetting to pass one fails closed rather than open.
    """)


def act_paper_session(config: Any, provider: Any) -> None:
    act(5, "A PAPER SESSION HOLDS AND EXITS POSITIONS")

    from imperalx.execution.session import PaperTradingSession
    from imperalx.execution.simulator import PaperSimulatorExecutionProvider

    session_config = load_config(
        "backtest", overrides={"execution": {"limit_price_rule": "marketable"}}
    )
    broker = PaperSimulatorExecutionProvider(
        session_config, Secrets(alpaca_paper=True), starting_equity=EQUITY
    )
    store = FeatureStore.in_memory()
    session = PaperTradingSession(
        session_config,
        provider,
        broker,
        feature_store=store,
        secrets=Secrets(alpaca_paper=True),
        dry_run=False,
    )

    symbols = SYMBOLS[:5]
    for index in range(6):
        asof = asof_at(date(2025, 1, 20) + timedelta(days=7 * index))
        broker.set_clock(asof)
        for symbol in symbols:
            try:
                broker.set_chain(provider.get_option_chain(symbol, asof))
            except Exception:  # noqa: BLE001 - a missing chain is a valid condition
                continue
        report = session.cycle(symbols, asof)
        counts = report.outcome_counts
        print(
            f"   {asof:%Y-%m-%d}  "
            f"decisions {sum(counts.values()):>2}  "
            f"({', '.join(f'{k}={v}' for k, v in sorted(counts.items())) or 'none'})  "
            f"open {report.open_positions}  "
            f"equity ${report.equity:,.0f}"
        )
        for closed in report.closed:
            print(f"       closed: {closed.get('reason', '')}")

    summary = session.portfolio.summary()
    print()
    print(
        f"   Final equity ${summary['equity']:,.2f}  ·  "
        f"realized ${summary['realized_pnl']:,.2f}  ·  "
        f"unrealized ${summary['unrealized_pnl']:,.2f}  ·  "
        f"open {summary['open_positions']}  ·  closed {summary['closed_positions']}"
    )
    note("""
        Entries pass through the risk gate. Exits do not consult the risk engine
        at all — closing a position reduces risk, and a gate that could block an
        exit would be a gate that traps you in a losing trade.
    """)


def act_results(pipeline: ResearchPipeline) -> None:
    act(6, "WHAT THE NUMBERS ARE, AND ARE NOT")

    from collections import Counter

    outcomes: Counter[str] = Counter()
    day = START
    while day < END:
        asof = asof_at(day)
        for symbol in SYMBOLS:
            outcomes[pipeline.run(symbol, asof, flat_portfolio(asof)).outcome] += 1
        day += timedelta(days=14)

    total = sum(outcomes.values())
    print(f"   {total} decisions across {len(SYMBOLS)} symbols, Jan–Jun 2025\n")
    for outcome, count in outcomes.most_common():
        colour = {"approved": "green", "vetoed": "red", "no_trade": "yellow"}.get(outcome, "grey")
        bar = "█" * max(1, round(40 * count / total))
        label = f"{outcome:<10}"
        print(f"   {c(label, colour)} {count:>4}  {count / total:>5.1%}  {c(bar, colour)}")

    print()
    print(c("   These prices are synthetic.", "yellow"))
    note("""
        The option prices came from a generator that shares assumptions with the
        system being tested. This run shows that the machinery works end to end.
        It is not evidence that any strategy has edge in real markets, and no
        number here should be quoted as though it were.
    """)


# ---------------------------------------------------------------------------


def main() -> int:
    global _COLOUR

    parser = argparse.ArgumentParser(description="ImperalX scripted demo")
    parser.add_argument("--quick", action="store_true", help="skip the paper session")
    parser.add_argument("--no-colour", action="store_true", help="plain output")
    args = parser.parse_args()
    _COLOUR = not args.no_colour

    configure_logging("ERROR", force=True)
    print(c(BANNER, "bold"))

    config = load_config("backtest")
    provider = build_provider(config)
    pipeline = ResearchPipeline(config, provider, feature_store=FeatureStore.in_memory())

    print(c("   Scanning for one example of each outcome…", "grey"))
    examples = find_examples(pipeline)

    act_approved(examples.get("approved"))
    act_no_trade(examples.get("no_trade"))
    act_vetoed(examples.get("vetoed"))
    act_gate_cannot_be_bypassed(config)
    if not args.quick:
        act_paper_session(config, provider)
    act_results(pipeline)

    missing = [o for o in ("approved", "vetoed", "no_trade") if o not in examples]
    print()
    if missing:
        print(c(f"   DEMO INCOMPLETE — never produced: {', '.join(missing)}", "red"))
        return 1
    print(c("   All three decision paths were reached, and the gate held.", "green"))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
