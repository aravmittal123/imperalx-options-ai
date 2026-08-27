#!/usr/bin/env python3
"""Submit one tiny test order to the Alpaca **paper** account (spec §29).

The safest possible version of this script:

1. confirms paper mode before doing anything;
2. builds a real, risk-approved order and prints it in full;
3. **requires an explicit typed confirmation** — no ``--yes`` flag, because a
   flag is exactly what gets left in a shell history and re-run by accident;
4. submits, polls to a terminal state, and reports what happened;
5. never touches a live endpoint, because no live path exists in this codebase.

Default mode is the internal simulator, which exercises the whole path with no
network at all. ``--provider alpaca_api`` is what reaches the paper account.

    python scripts/test_paper_order.py --symbol SPY
    python scripts/test_paper_order.py --symbol SPY --provider alpaca_api
"""

from __future__ import annotations

import argparse
import sys
from datetime import UTC, datetime
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from imperalx.config import enforce_paper_mode, get_secrets, load_config  # noqa: E402
from imperalx.data.base import build_provider  # noqa: E402
from imperalx.data.schemas import PortfolioState  # noqa: E402
from imperalx.errors import ImperalXError  # noqa: E402
from imperalx.execution.base import build_provider as build_execution  # noqa: E402
from imperalx.execution.order_builder import build_order, describe_order  # noqa: E402
from imperalx.logging import configure_logging  # noqa: E402
from imperalx.pipeline import ResearchPipeline  # noqa: E402

CONFIRMATION = "SUBMIT PAPER ORDER"


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--symbol", default="SPY")
    parser.add_argument("--env", default="paper")
    parser.add_argument(
        "--provider",
        default="simulator",
        choices=["simulator", "alpaca_api", "alpaca_mcp", "alpaca_cli"],
    )
    parser.add_argument("--equity", type=float, default=100_000.0)
    args = parser.parse_args()

    configure_logging("INFO", force=True)
    config = load_config(args.env, overrides={"execution": {"provider": args.provider}})
    secrets = get_secrets()

    # ---- 1. paper mode ----
    try:
        enforce_paper_mode(config, secrets)
    except ImperalXError as exc:
        print(f"REFUSING TO RUN: {exc}")
        return 2
    print(
        f"Paper mode confirmed (mode={config.execution.mode}, ALPACA_PAPER={secrets.alpaca_paper})"
    )

    # ---- 2. build a real, risk-approved order ----
    asof = datetime.now(tz=UTC).replace(hour=16, minute=0, second=0, microsecond=0)
    data = build_provider(config, secrets)
    pipeline = ResearchPipeline(config, data)
    portfolio = PortfolioState(
        asof=asof,
        equity=args.equity,
        cash=args.equity,
        peak_equity=args.equity,
        start_of_day_equity=args.equity,
    )

    try:
        result = pipeline.run(args.symbol, asof, portfolio)
    except ImperalXError as exc:
        print(f"Pipeline failed: {exc}")
        return 1

    if result.outcome == "no_trade":
        reason = result.selection.reasons[0] if result.selection else "no candidate"
        print(f"\nNO_TRADE for {args.symbol}: {reason}")
        print("Nothing to submit. That is a valid outcome, not an error.")
        return 0
    if result.outcome == "vetoed":
        print(f"\nRisk engine VETOED this trade: {result.risk_decision.reasons[0]}")
        print("Nothing to submit.")
        return 0
    if result.approved is None or result.risk_decision is None:
        print(f"\nRun did not reach a decision (stage: {result.stage_reached}).")
        return 1

    order = build_order(result.approved, result.risk_decision, config)

    # ---- 3. show it, and require a typed confirmation ----
    print("\n" + "=" * 70)
    print("PROPOSED PAPER ORDER")
    print("=" * 70)
    print(f"  {describe_order(order)}")
    print(f"  provider:          {args.provider}")
    print(f"  risk score:        {result.risk_decision.risk_score:.3f}")
    print(f"  authorised size:   {result.risk_decision.max_position_size} contract(s)")
    print(f"  max loss at size:  ${result.approved.total_max_loss:,.2f}")
    print(f"  client order id:   {order.client_order_id}")
    print("  legs:")
    for leg in order.legs:
        print(
            f"    {leg.side.value.upper():<5} {leg.quantity}x {leg.symbol} ({leg.position_intent.value})"
        )
    print("=" * 70)

    print(f"\nType exactly '{CONFIRMATION}' to submit, or anything else to abort.")
    try:
        answer = input("> ").strip()
    except (EOFError, KeyboardInterrupt):
        print("\nAborted.")
        return 0

    if answer != CONFIRMATION:
        print("Aborted. Nothing was submitted.")
        return 0

    # ---- 4. submit ----
    execution_provider = build_execution(config, secrets)
    if args.provider == "simulator" and result.market_state and result.market_state.chain:
        execution_provider.set_chain(result.market_state.chain)  # type: ignore[attr-defined]

    try:
        execution = execution_provider.submit_order(order, result.risk_decision)
    except ImperalXError as exc:
        print(f"\nSubmission failed: {exc}")
        return 1

    # ---- 5. report ----
    print("\n" + "=" * 70)
    print("RESULT")
    print("=" * 70)
    for key, value in execution.to_audit().items():
        print(f"  {key:<20} {value}")

    if execution.order_id:
        try:
            print("\nOrder status from the broker:")
            status = execution_provider.get_order(execution.order_id)
            for key in ("id", "status", "filled_qty", "filled_avg_price"):
                if key in status:
                    print(f"  {key:<20} {status[key]}")
        except ImperalXError as exc:
            print(f"  could not fetch status: {exc}")

    print("\nPaper only. No live endpoint was contacted.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
