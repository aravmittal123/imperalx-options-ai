from __future__ import annotations

from pathlib import Path

import pandas as pd


CSV = Path("artifacts/backtest/trades.csv")
OUT = Path("artifacts/backtest/research")


def profit_factor(pnl: pd.Series) -> float:
    gross_profit = pnl[pnl > 0].sum()
    gross_loss = -pnl[pnl < 0].sum()

    if gross_loss == 0:
        return float("inf") if gross_profit > 0 else 0.0

    return float(gross_profit / gross_loss)


def summarize(group: pd.DataFrame) -> pd.Series:
    pnl = group["pnl"]

    return pd.Series(
        {
            "trades": len(group),
            "avg_pnl": pnl.mean(),
            "median_pnl": pnl.median(),
            "win_rate": (pnl > 0).mean(),
            "profit_factor": profit_factor(pnl),
            "avg_return_on_risk": group["return_on_risk"].mean(),
        }
    )


def main() -> None:
    if not CSV.exists():
        raise FileNotFoundError(f"Missing {CSV}")

    OUT.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(CSV)

    # ------------------------------------------------------------
    # Strategy
    # ------------------------------------------------------------
    strategy = (
        df.groupby("strategy", dropna=False)
        .apply(summarize, include_groups=False)
        .reset_index()
    )
    strategy.to_csv(OUT / "strategy_summary.csv", index=False)

    # ------------------------------------------------------------
    # Strategy x regime
    # ------------------------------------------------------------
    regime = (
        df.groupby(["strategy", "regime_label"], dropna=False)
        .apply(summarize, include_groups=False)
        .reset_index()
        .sort_values(["strategy", "trades"], ascending=[True, False])
    )
    regime.to_csv(OUT / "strategy_regime.csv", index=False)

    # ------------------------------------------------------------
    # Score calibration
    # ------------------------------------------------------------
    df["score_bucket"] = pd.cut(
        df["strategy_score"],
        bins=[0.0, 0.60, 0.65, 0.70, 0.75, 0.80, 0.85, 1.0],
        right=False,
    )

    score = (
        df.groupby("score_bucket", observed=False)
        .apply(summarize, include_groups=False)
        .reset_index()
    )
    score.to_csv(OUT / "score_calibration.csv", index=False)

    # ------------------------------------------------------------
    # Confidence calibration
    # ------------------------------------------------------------
    df["confidence_bucket"] = pd.cut(
        df["confidence"],
        bins=[0.0, 0.50, 0.55, 0.60, 0.65, 0.70, 0.75, 0.80, 1.0],
        right=False,
    )

    confidence = (
        df.groupby("confidence_bucket", observed=False)
        .apply(summarize, include_groups=False)
        .reset_index()
    )
    confidence.to_csv(OUT / "confidence_calibration.csv", index=False)

    # ------------------------------------------------------------
    # Exit analysis
    # ------------------------------------------------------------
    exits = (
        df.groupby(["strategy", "exit_reason"], dropna=False)
        .apply(summarize, include_groups=False)
        .reset_index()
    )
    exits.to_csv(OUT / "exit_analysis.csv", index=False)

    print(f"Research reports written to {OUT}")


if __name__ == "__main__":
    main()