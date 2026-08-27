#!/usr/bin/env python3
"""First-run setup: create `.env`, check dependencies, report what is missing.

python scripts/setup_env.py
"""

from __future__ import annotations

import shutil
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))


def main() -> int:
    print("ImperalX setup\n" + "=" * 60)

    env_file = REPO_ROOT / ".env"
    template = REPO_ROOT / ".env.example"
    if env_file.exists():
        print(f"  .env already exists at {env_file} — leaving it alone")
    else:
        shutil.copy(template, env_file)
        print(f"  created {env_file} from .env.example")
        print("  edit it to add your Alpaca paper credentials (optional)")

    for directory in ("artifacts", "data/cache", "data/fixtures"):
        (REPO_ROOT / directory).mkdir(parents=True, exist_ok=True)
    print("  created artifacts/ and data/ directories")

    print("\nRunning diagnostics…\n" + "=" * 60)
    from imperalx.cli.diagnostics import run_doctor

    report = run_doctor("default")
    for check in report["checks"]:
        status = "PASS" if check["ok"] else ("SKIP" if check["ok"] is None else "FAIL")
        print(f"  [{status}] {check['name']:<24} {check['detail']}")

    print("\n" + "=" * 60)
    if report["ok"]:
        print("Ready. Next:")
        print("  imperalx strategy list")
        print("  imperalx strategy evaluate --symbol SPY --env backtest --asof 2025-01-20")
        print("  python scripts/smoke_test.py")
        return 0
    print("Some checks failed — see the detail column above.")
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
