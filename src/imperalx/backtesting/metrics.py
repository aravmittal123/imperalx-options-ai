"""Backtest performance metrics (spec §18, §43).

Spec §18 is right that no single metric is sufficient, and this module is built
around that: it computes a dozen, and the report shows them together.

**Why total P&L alone is misleading.**  It says nothing about how much risk was
taken, how it was distributed over time, or whether one trade produced all of
it.  Hence profit factor, drawdown, the Sharpe- and Sortino-like ratios, and —
the one most often omitted — the tail-loss statistics, which answer "how bad was
the worst 5% of trades" rather than "what was the average".

**Why the risk-adjusted ratios are called "-like".**  Sharpe and Sortino assume
returns are roughly normal, i.i.d., and measured over enough periods to estimate
a standard deviation.  An options strategy's returns are none of those things:
they are skewed by construction (a long straddle loses small often and wins big
rarely; a condor does the reverse), and a backtest of 40 trades cannot support
the estimate.  The numbers are computed because they are comparable across
strategies, and they are labelled to keep anyone from quoting them as though
they were an equity manager's Sharpe.

Every function degrades honestly: too little data returns ``None`` rather than a
number that looks authoritative.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Any

import numpy as np

MIN_OBSERVATIONS_FOR_RATIO = 20
TRADING_DAYS = 252


@dataclass(frozen=True, slots=True)
class PerformanceMetrics:
    """The full metric set for one strategy or one whole backtest."""

    trades: int
    wins: int
    losses: int
    total_pnl: float
    win_rate: float | None
    average_trade: float | None
    average_win: float | None
    average_loss: float | None
    profit_factor: float | None
    expectancy: float | None
    max_drawdown: float
    max_drawdown_dollars: float
    sharpe_like: float | None
    sortino_like: float | None
    calmar_like: float | None
    total_return: float | None
    annualized_return: float | None
    worst_trade: float | None
    best_trade: float | None
    tail_loss_p95: float | None
    average_holding_days: float | None
    exposure_pct: float | None
    fees_paid: float = 0.0
    slippage_paid: float = 0.0
    caveats: tuple[str, ...] = field(default_factory=tuple)

    def to_dict(self) -> dict[str, Any]:
        d = {
            "trades": self.trades,
            "wins": self.wins,
            "losses": self.losses,
            "total_pnl": _r(self.total_pnl, 2),
            "win_rate": _r(self.win_rate),
            "average_trade": _r(self.average_trade, 2),
            "average_win": _r(self.average_win, 2),
            "average_loss": _r(self.average_loss, 2),
            "profit_factor": _r(self.profit_factor),
            "expectancy": _r(self.expectancy, 2),
            "max_drawdown": _r(self.max_drawdown),
            "max_drawdown_dollars": _r(self.max_drawdown_dollars, 2),
            "sharpe_like": _r(self.sharpe_like),
            "sortino_like": _r(self.sortino_like),
            "calmar_like": _r(self.calmar_like),
            "total_return": _r(self.total_return),
            "annualized_return": _r(self.annualized_return),
            "worst_trade": _r(self.worst_trade, 2),
            "best_trade": _r(self.best_trade, 2),
            "tail_loss_p95": _r(self.tail_loss_p95, 2),
            "average_holding_days": _r(self.average_holding_days, 2),
            "exposure_pct": _r(self.exposure_pct),
            "fees_paid": _r(self.fees_paid, 2),
            "slippage_paid": _r(self.slippage_paid, 2),
            "caveats": list(self.caveats),
        }
        return d


def _r(v: float | None, nd: int = 4) -> float | None:
    return None if v is None else round(v, nd)


# ---------------------------------------------------------------------------
# Trade-level
# ---------------------------------------------------------------------------


def win_rate(pnls: Sequence[float]) -> float | None:
    return (sum(1 for p in pnls if p > 0) / len(pnls)) if pnls else None


def profit_factor(pnls: Sequence[float]) -> float | None:
    """Gross wins / gross losses. ``None`` with no losses — not infinity.

    Reporting infinity for a strategy that has not yet lost invites treating a
    small lucky sample as a perfect strategy.
    """
    gross_win = sum(p for p in pnls if p > 0)
    gross_loss = -sum(p for p in pnls if p < 0)
    if gross_loss <= 0:
        return None
    return gross_win / gross_loss


def expectancy(pnls: Sequence[float]) -> float | None:
    """Expected dollars per trade: ``p*avg_win - (1-p)*avg_loss``."""
    if not pnls:
        return None
    return float(np.mean(pnls))


def tail_loss(pnls: Sequence[float], percentile: float = 95.0) -> float | None:
    """Average of the worst ``100-percentile``% of trades.

    Conditional expected shortfall, not the percentile itself: it answers "when
    it goes badly, how badly" rather than "what is the cutoff".
    """
    losses = sorted(p for p in pnls if p < 0)
    if len(losses) < 5:
        return None
    cutoff = max(1, int(len(losses) * (100.0 - percentile) / 100.0))
    return float(np.mean(losses[:cutoff]))


# ---------------------------------------------------------------------------
# Curve-level
# ---------------------------------------------------------------------------


def max_drawdown(equity: Sequence[float]) -> tuple[float, float]:
    """``(fractional drawdown, dollar drawdown)`` — the deepest peak to trough."""
    if len(equity) < 2:
        return 0.0, 0.0
    arr = np.array(equity, dtype=float)
    running_peak = np.maximum.accumulate(arr)
    drawdowns = (running_peak - arr) / np.where(running_peak > 0, running_peak, 1.0)
    dollar = float(np.max(running_peak - arr))
    return float(np.max(drawdowns)), dollar


def returns_from(equity: Sequence[float]) -> np.ndarray:
    arr = np.array(equity, dtype=float)
    if len(arr) < 2:
        return np.array([])
    prev = arr[:-1]
    return np.where(prev > 0, (arr[1:] - prev) / np.where(prev > 0, prev, 1.0), 0.0)


def sharpe_like(
    equity: Sequence[float], risk_free: float = 0.0, periods: int = TRADING_DAYS
) -> float | None:
    """Annualised return over annualised volatility. See the module docstring
    for why this is not a Sharpe ratio."""
    rets = returns_from(equity)
    if len(rets) < MIN_OBSERVATIONS_FOR_RATIO:
        return None
    std = float(np.std(rets, ddof=1))
    if std <= 1e-12:
        return None
    excess = float(np.mean(rets)) - risk_free / periods
    return (excess / std) * math.sqrt(periods)


def sortino_like(
    equity: Sequence[float], risk_free: float = 0.0, periods: int = TRADING_DAYS
) -> float | None:
    """Like :func:`sharpe_like` but penalising only downside deviation."""
    rets = returns_from(equity)
    if len(rets) < MIN_OBSERVATIONS_FOR_RATIO:
        return None
    target = risk_free / periods
    downside = rets[rets < target]
    if len(downside) < 2:
        return None
    dd = float(np.sqrt(np.mean((downside - target) ** 2)))
    if dd <= 1e-12:
        return None
    return ((float(np.mean(rets)) - target) / dd) * math.sqrt(periods)


def calmar_like(annualized_return: float | None, max_dd: float) -> float | None:
    """Annualised return over maximum drawdown."""
    if annualized_return is None or max_dd <= 1e-9:
        return None
    return annualized_return / max_dd


def annualized_return(total_return: float | None, days: int) -> float | None:
    """Geometric annualisation. ``None`` under 60 days — annualising a two-week
    result produces a number that is arithmetically correct and completely
    meaningless."""
    if total_return is None or days < 60:
        return None
    if total_return <= -1.0:
        return -1.0
    return (1.0 + total_return) ** (365.0 / days) - 1.0


# ---------------------------------------------------------------------------
# Assembly
# ---------------------------------------------------------------------------


def compute(
    pnls: Sequence[float],
    equity_curve: Sequence[float],
    *,
    initial_equity: float,
    days: int,
    holding_days: Sequence[float] = (),
    fees: float = 0.0,
    slippage: float = 0.0,
    exposure_pct: float | None = None,
) -> PerformanceMetrics:
    """Build the full metric set, attaching caveats where the sample is thin."""
    caveats: list[str] = []
    n = len(pnls)

    if n < 30:
        caveats.append(f"only {n} trades: win rate and profit factor have very wide error bars")
    if len(equity_curve) < MIN_OBSERVATIONS_FOR_RATIO:
        caveats.append("too few equity observations for risk-adjusted ratios")
    if days < 365:
        caveats.append(f"backtest spans {days} days: less than one full market cycle")

    wins = [p for p in pnls if p > 0]
    losses = [p for p in pnls if p < 0]
    total = float(sum(pnls))
    total_ret = total / initial_equity if initial_equity > 0 else None
    ann = annualized_return(total_ret, days)
    dd_pct, dd_dollars = max_drawdown(equity_curve)

    return PerformanceMetrics(
        trades=n,
        wins=len(wins),
        losses=len(losses),
        total_pnl=total,
        win_rate=win_rate(pnls),
        average_trade=expectancy(pnls),
        average_win=float(np.mean(wins)) if wins else None,
        average_loss=float(np.mean(losses)) if losses else None,
        profit_factor=profit_factor(pnls),
        expectancy=expectancy(pnls),
        max_drawdown=dd_pct,
        max_drawdown_dollars=dd_dollars,
        sharpe_like=sharpe_like(equity_curve),
        sortino_like=sortino_like(equity_curve),
        calmar_like=calmar_like(ann, dd_pct),
        total_return=total_ret,
        annualized_return=ann,
        worst_trade=min(pnls) if pnls else None,
        best_trade=max(pnls) if pnls else None,
        tail_loss_p95=tail_loss(pnls),
        average_holding_days=float(np.mean(holding_days)) if len(holding_days) else None,
        exposure_pct=exposure_pct,
        fees_paid=fees,
        slippage_paid=slippage,
        caveats=tuple(caveats),
    )


def empty() -> PerformanceMetrics:
    """Metrics for a backtest that produced no trades — a real, reportable result."""
    return PerformanceMetrics(
        trades=0,
        wins=0,
        losses=0,
        total_pnl=0.0,
        win_rate=None,
        average_trade=None,
        average_win=None,
        average_loss=None,
        profit_factor=None,
        expectancy=None,
        max_drawdown=0.0,
        max_drawdown_dollars=0.0,
        sharpe_like=None,
        sortino_like=None,
        calmar_like=None,
        total_return=0.0,
        annualized_return=None,
        worst_trade=None,
        best_trade=None,
        tail_loss_p95=None,
        average_holding_days=None,
        exposure_pct=0.0,
        caveats=("no trades were taken: the system declined every opportunity",),
    )


__all__ = [
    "PerformanceMetrics",
    "annualized_return",
    "calmar_like",
    "compute",
    "empty",
    "expectancy",
    "max_drawdown",
    "profit_factor",
    "returns_from",
    "sharpe_like",
    "sortino_like",
    "tail_loss",
    "win_rate",
]
