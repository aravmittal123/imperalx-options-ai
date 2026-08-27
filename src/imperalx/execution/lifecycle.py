"""Position lifecycle: exit rules and leg pricing, shared by research and production.

This module exists for the same reason :mod:`imperalx.pipeline` does. The
backtester decides when to close a position; so does the live paper session. If
those were two implementations, a strategy could exit on a profit target in
research and drift to expiry in production, and the backtest would be measuring
something the system does not do.

So there is one implementation, here, and both call it.

Two responsibilities:

``exit_reason``
    Given a position, the clock and the exit configuration, should this position
    be closed and why? Pure function — no I/O, no state.

``leg_quotes``
    Price every leg of a position. Tries the day's chain first, then falls back
    to per-contract quotes for legs that have drifted outside the chain's strike
    band — which is the common case for a position that has moved in our favour,
    and therefore exactly when the mark matters most.
"""

from __future__ import annotations

from datetime import datetime
from typing import Any

from imperalx.config import BacktestConfig
from imperalx.data.base import DataProvider
from imperalx.data.schemas import OptionChain, OptionContract
from imperalx.errors import CalculationError, ImperalXError
from imperalx.logging import get_logger
from imperalx.portfolio.positions import ExitReason, Position

log = get_logger("execution.lifecycle")


# ---------------------------------------------------------------------------
# Exit rules
# ---------------------------------------------------------------------------


def exit_reason(position: Position, asof: datetime, cfg: BacktestConfig) -> ExitReason | None:
    """Should this position be closed now, and why?

    ``None`` means hold. Expiry is handled by the caller and takes precedence
    over everything here — an expired position settles regardless of what any
    other rule would have said.

    The three rules:

    ``fixed_days``
        Close after ``hold_days``. Simple and predictable; makes backtest
        results easy to attribute, which is why it is the research default.

    ``expiry``
        Hold to expiration. Realistic for defined-risk structures, and it lets
        the full payoff curve play out — at the cost of tying up the risk budget.

    ``target_or_stop``
        Close at a profit target or a stop, both expressed as fractions of
        ``max_loss``. Note the **time stop** underneath: without it a position
        that never reaches either threshold drifts to expiry, which is not what
        "target or stop" means and quietly changes the strategy's holding-period
        profile.
    """
    held_days = (asof - position.entry_time).days

    if cfg.exit_rule == "fixed_days":
        return ExitReason.TIME_EXIT if held_days >= cfg.hold_days else None

    if cfg.exit_rule == "expiry":
        return None  # the caller settles at expiration

    if cfg.exit_rule == "target_or_stop":
        risk = position.max_loss
        if risk > 0:
            pnl = position.unrealized_pnl
            if pnl >= cfg.profit_target_pct * risk:
                return ExitReason.PROFIT_TARGET
            if pnl <= -cfg.stop_loss_pct * risk:
                return ExitReason.STOP_LOSS
        if held_days >= cfg.hold_days * 3:
            return ExitReason.TIME_EXIT
        return None

    raise CalculationError("unknown exit rule", rule=cfg.exit_rule)


def should_settle(position: Position, asof: datetime) -> bool:
    """Has this position reached expiration?"""
    return position.expiration <= asof.date()


def describe_exit(position: Position, reason: ExitReason, asof: datetime) -> str:
    """One line explaining why a position is being closed."""
    held = (asof - position.entry_time).days
    # `.pnl` is realised once closed and unrealised while open, so this reads
    # correctly whether it is called before or after `close_position`.
    pnl = position.pnl
    detail = {
        ExitReason.PROFIT_TARGET: f"profit target hit (+{pnl:,.0f} on {position.max_loss:,.0f} risked)",
        ExitReason.STOP_LOSS: f"stop loss hit ({pnl:,.0f} on {position.max_loss:,.0f} risked)",
        ExitReason.TIME_EXIT: f"time exit after {held} days",
        ExitReason.EXPIRY: "expired",
        ExitReason.RISK_HALT: "risk engine halted trading",
        ExitReason.MANUAL: "closed manually",
    }.get(reason, str(reason))
    return f"{position.symbol} {position.strategy}: {detail}"


# ---------------------------------------------------------------------------
# Leg pricing
# ---------------------------------------------------------------------------


def leg_quotes(
    position: Position,
    provider: DataProvider,
    asof: datetime,
    chains: dict[str, OptionChain] | None = None,
) -> dict[str, OptionContract] | None:
    """Quotes for every leg, or ``None`` if any leg cannot be priced.

    The day's chain is filtered to a strike band around *today's* spot. An open
    position's legs drift outside that band as the underlying moves, so pricing
    a position from the current chain fails precisely when the position has moved
    the most. This falls back to :meth:`DataProvider.price_contracts` for the
    legs the chain no longer covers.

    Returns ``None`` rather than a partial result: a position marked from three
    of its four legs is worse than one marked not at all, because it looks like a
    number.
    """
    found: dict[str, OptionContract] = {}

    chain = (chains or {}).get(position.symbol)
    if chain is not None:
        by_symbol = {c.symbol: c for c in chain.contracts}
        for leg in position.legs:
            contract = by_symbol.get(leg.symbol)
            if contract is not None and contract.quote is not None:
                found[leg.symbol] = contract

    missing = [leg.symbol for leg in position.legs if leg.symbol not in found]
    if missing:
        try:
            found.update(provider.price_contracts(missing, asof))
        except ImperalXError as exc:
            log.warning(
                "could not price position legs",
                position_id=position.position_id,
                missing=len(missing),
                error=str(exc),
            )
            return None

    if not all(leg.symbol in found for leg in position.legs):
        return None
    return found


def pricing_chain(
    position: Position,
    quotes: dict[str, OptionContract],
    underlying_price: float,
    asof: datetime,
) -> OptionChain:
    """Wrap per-leg quotes as a chain, for the cost model to price against."""
    return OptionChain.model_construct(
        underlying=position.symbol,
        asof=asof,
        underlying_price=underlying_price,
        contracts=tuple(quotes.values()),
    )


def mark_position(
    position: Position,
    provider: DataProvider,
    asof: datetime,
    chains: dict[str, OptionChain] | None = None,
) -> float | None:
    """Mark one position to market. ``None`` when it could not be priced."""
    quotes = leg_quotes(position, provider, asof, chains)
    if quotes is None:
        return None
    try:
        return position.mark_to_market(quotes)
    except CalculationError as exc:
        log.warning("mark failed", position_id=position.position_id, error=str(exc))
        return None


def portfolio_greeks(positions: list[Position]) -> dict[str, Any]:
    """Net portfolio Greeks, or ``None`` per Greek where any position lacks it."""
    from imperalx.portfolio.exposure import net_greeks

    return net_greeks(positions)


__all__ = [
    "describe_exit",
    "exit_reason",
    "leg_quotes",
    "mark_position",
    "portfolio_greeks",
    "pricing_chain",
    "should_settle",
]
