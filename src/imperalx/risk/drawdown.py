"""Drawdown protection.

A ladder rather than a single cliff.  A hard stop at 10% and nothing before it
means the system trades at full size all the way down to the stop, which is the
worst possible sizing profile: largest positions taken while performance is
deteriorating.

The ladder in ``configs/risk.yaml`` de-risks progressively:

    4% drawdown  -> size x0.75
    7% drawdown  -> size x0.50
    10% drawdown -> size x0.00   (hard stop)

Two independent limits are enforced: peak-to-trough drawdown, and a *daily* loss
limit that halts trading for the session regardless of the drawdown from peak.
The daily limit catches the case the drawdown ladder misses — a sharp loss from
a fresh equity high, where drawdown-from-peak is still small.

Recovery is deliberately not automatic beyond the ladder: the ladder re-widens
as equity recovers, but a hard stop is a hard stop for the session, and a human
decides whether to resume.
"""

from __future__ import annotations

from imperalx.config import RiskConfig
from imperalx.data.schemas import PortfolioState
from imperalx.risk.veto import RiskCheck


def evaluate(portfolio: PortfolioState | None, cfg: RiskConfig) -> list[RiskCheck]:
    """Drawdown and daily-loss checks."""
    if portfolio is None:
        # No portfolio state is not "no drawdown" — it is an unknown, and the
        # honest response is to warn rather than to assume everything is fine.
        return [
            RiskCheck.warn(
                "drawdown_state_unknown",
                "no portfolio state supplied; drawdown limits could not be evaluated",
            )
        ]

    checks: list[RiskCheck] = []
    dd = portfolio.drawdown

    # ---- hard stop ----
    if dd >= cfg.max_drawdown:
        checks.append(
            RiskCheck.block(
                "max_drawdown",
                f"drawdown {dd:.2%} is at or beyond the hard stop {cfg.max_drawdown:.2%}; "
                f"trading is halted",
                observed=dd,
                limit=cfg.max_drawdown,
            )
        )
        return checks

    # ---- ladder ----
    applicable = [rung for rung in cfg.drawdown_ladder if dd >= rung.threshold]
    if applicable:
        rung = applicable[-1]  # deepest breached rung wins
        if rung.size_multiplier <= 0:
            checks.append(
                RiskCheck.block(
                    "drawdown_ladder",
                    f"drawdown {dd:.2%} breached the {rung.threshold:.2%} rung: {rung.label}",
                    observed=dd,
                    limit=rung.threshold,
                )
            )
            return checks
        checks.append(
            RiskCheck.reduce(
                "drawdown_ladder",
                f"drawdown {dd:.2%} breached the {rung.threshold:.2%} rung: {rung.label}",
                multiplier=rung.size_multiplier,
                observed=dd,
                limit=rung.threshold,
            )
        )
    else:
        checks.append(
            RiskCheck.ok(
                "drawdown",
                f"drawdown {dd:.2%} is within limits",
                observed=dd,
                limit=cfg.max_drawdown,
            )
        )

    # ---- daily loss limit ----
    daily = portfolio.daily_pnl_pct
    if daily < -cfg.daily_loss_limit:
        checks.append(
            RiskCheck.block(
                "daily_loss_limit",
                f"today's loss {daily:.2%} exceeds the daily limit "
                f"{-cfg.daily_loss_limit:.2%}; no new trades today",
                observed=abs(daily),
                limit=cfg.daily_loss_limit,
            )
        )
    else:
        checks.append(
            RiskCheck.ok(
                "daily_loss_limit",
                f"daily P&L {daily:+.2%} is within limits",
                observed=abs(min(0.0, daily)),
                limit=cfg.daily_loss_limit,
            )
        )

    return checks


def size_multiplier(portfolio: PortfolioState | None, cfg: RiskConfig) -> float:
    """Size scaling implied by the current drawdown, in ``[0, 1]``."""
    if portfolio is None:
        return 1.0
    dd = portfolio.drawdown
    if dd >= cfg.max_drawdown:
        return 0.0
    applicable = [rung for rung in cfg.drawdown_ladder if dd >= rung.threshold]
    return applicable[-1].size_multiplier if applicable else 1.0


def status(portfolio: PortfolioState | None, cfg: RiskConfig) -> dict[str, object]:
    """Snapshot for ``imperalx risk check`` and the dashboard."""
    if portfolio is None:
        return {"state": "unknown", "reason": "no portfolio state"}
    dd = portfolio.drawdown
    mult = size_multiplier(portfolio, cfg)
    if mult <= 0:
        state = "halted"
    elif mult < 1.0:
        state = "de-risked"
    else:
        state = "normal"
    return {
        "state": state,
        "drawdown": round(dd, 5),
        "max_drawdown": cfg.max_drawdown,
        "size_multiplier": mult,
        "daily_pnl_pct": round(portfolio.daily_pnl_pct, 5),
        "daily_loss_limit": cfg.daily_loss_limit,
        "equity": round(portfolio.equity, 2),
        "peak_equity": round(portfolio.peak_equity or portfolio.equity, 2),
    }


__all__ = ["evaluate", "size_multiplier", "status"]
