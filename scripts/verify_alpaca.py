#!/usr/bin/env python3
"""Verify Alpaca paper connectivity (spec §29).

Read-only. Places no orders. Every check reports PASS, FAIL or SKIP with a
reason, so running this without credentials produces a useful report rather than
a stack trace.

    python scripts/verify_alpaca.py [--env paper] [--json]
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from imperalx.cli.verify import verify_alpaca  # noqa: E402
from imperalx.logging import configure_logging  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--env", default="paper")
    parser.add_argument("--json", action="store_true")
    args = parser.parse_args()

    configure_logging("WARNING", force=True)
    report = verify_alpaca(args.env)

    if args.json:
        print(json.dumps(report, indent=2, default=str))
        return 0 if report["ok"] else 1

    print(f"\nAlpaca verification — env '{args.env}'\n" + "=" * 60)
    for check in report["checks"]:
        status = "PASS" if check["ok"] else ("SKIP" if check["ok"] is None else "FAIL")
        print(f"  [{status}] {check['name']:<26} {check['detail']}")
    print("=" * 60)
    print("OK — no orders were placed." if report["ok"] else "Some checks failed. See above.")
    return 0 if report["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
