"""Portfolio exposure and concentration limits.

Per-trade risk limits alone are not portfolio risk management.  Twenty
independent trades each risking 1% of equity is a 20% position if they all lose
together — and options positions in the same event, sector or direction very
much do lose together.

Exposure here is measured as **the sum of ``max_loss`` across open positions**,
not as notional or as premium paid.  For defined-risk structures that is the
economically meaningful number: it is what the account actually stands to lose
if every position goes to its worst case.  Notional would wildly overstate a
spread; premium paid would understate a credit structure.

Five concentration dimensions, each catching a different correlation:

* **per symbol** — two structures on the same underlying are one bet
* **per strategy** — five straddles is a bet on volatility, not five bets
* **per event** — three positions into the same Fed meeting is one position
* **per sector** — sector moves are the classic hidden correlation
* **correlated cluster** — the aggregate exposure across any of the above
"""

from __future__ import annotations

from imperalx.config import RiskConfig
from imperalx.data.schemas import MarketState, PortfolioState
from imperalx.risk.veto import RiskCheck
from imperalx.strategies.models import StrategyCandidate


def evaluate(
    candidate: StrategyCandidate,
    market_state: MarketState,
    portfolio: PortfolioState | None,
    cfg: RiskConfig,
    proposed_contracts: int = 1,
) -> list[RiskCheck]:
    if portfolio is None:
        return [
            RiskCheck.warn(
                "exposure_state_unknown",
                "no portfolio state supplied; exposure limits could not be evaluated",
            )
        ]

    checks: list[RiskCheck] = []
    equity = portfolio.equity

    # ---- aggregate exposure ----
    added = candidate.max_loss * proposed_contracts
    projected = (portfolio.gross_exposure + added) / equity if equity > 0 else 1.0
    if projected > cfg.max_portfolio_exposure:
        checks.append(
            RiskCheck.block(
                "portfolio_exposure",
                f"adding this trade takes portfolio exposure to {projected:.1%}, "
                f"above the maximum {cfg.max_portfolio_exposure:.1%}",
                observed=projected,
                limit=cfg.max_portfolio_exposure,
            )
        )
    else:
        checks.append(
            RiskCheck.ok(
                "portfolio_exposure",
                f"projected exposure {projected:.1%}",
                observed=projected,
                limit=cfg.max_portfolio_exposure,
            )
        )

    # ---- position count ----
    if portfolio.open_positions >= cfg.max_open_positions:
        checks.append(
            RiskCheck.block(
                "max_open_positions",
                f"{portfolio.open_positions} positions open, at the maximum {cfg.max_open_positions}",
                observed=float(portfolio.open_positions),
                limit=float(cfg.max_open_positions),
            )
        )
    else:
        checks.append(
            RiskCheck.ok(
                "max_open_positions",
                f"{portfolio.open_positions} positions open",
                observed=float(portfolio.open_positions),
                limit=float(cfg.max_open_positions),
            )
        )

    # ---- concentration dimensions ----
    event_key = _event_key(market_state)
    dimensions: list[tuple[str, int, int, str]] = [
        (
            "symbol_concentration",
            portfolio.positions_by_symbol.get(candidate.symbol, 0),
            cfg.max_positions_per_symbol,
            f"on {candidate.symbol}",
        ),
        (
            "strategy_concentration",
            portfolio.positions_by_strategy.get(candidate.strategy, 0),
            cfg.max_positions_per_strategy,
            f"using {candidate.strategy}",
        ),
        (
            "sector_concentration",
            portfolio.positions_by_sector.get(market_state.sector, 0),
            cfg.max_positions_per_sector,
            f"in the {market_state.sector} sector",
        ),
    ]
    if event_key:
        dimensions.append(
            (
                "event_concentration",
                portfolio.positions_by_event.get(event_key, 0),
                cfg.max_positions_per_event,
                f"tied to {event_key}",
            )
        )

    for name, current, limit, label in dimensions:
        if current >= limit:
            checks.append(
                RiskCheck.block(
                    name,
                    f"already holding {current} position(s) {label}, at the maximum {limit}",
                    observed=float(current),
                    limit=float(limit),
                )
            )
        else:
            checks.append(
                RiskCheck.ok(
                    name,
                    f"{current} position(s) {label}",
                    observed=float(current),
                    limit=float(limit),
                )
            )

    # ---- correlated cluster exposure ----
    cluster = _cluster_exposure(candidate, market_state, portfolio) + added
    cluster_pct = cluster / equity if equity > 0 else 1.0
    if cluster_pct > cfg.max_correlated_exposure:
        checks.append(
            RiskCheck.block(
                "correlated_exposure",
                f"correlated exposure would reach {cluster_pct:.1%}, above the maximum "
                f"{cfg.max_correlated_exposure:.1%} (same symbol, sector or event)",
                observed=cluster_pct,
                limit=cfg.max_correlated_exposure,
            )
        )
    else:
        checks.append(
            RiskCheck.ok(
                "correlated_exposure",
                f"correlated exposure {cluster_pct:.1%}",
                observed=cluster_pct,
                limit=cfg.max_correlated_exposure,
            )
        )

    return checks


def headroom(portfolio: PortfolioState | None, cfg: RiskConfig) -> float:
    """Dollars of additional ``max_loss`` the portfolio can still take on."""
    if portfolio is None or portfolio.equity <= 0:
        return 0.0
    budget = cfg.max_portfolio_exposure * portfolio.equity
    return max(0.0, budget - portfolio.gross_exposure)


def max_contracts_by_exposure(
    candidate: StrategyCandidate, portfolio: PortfolioState | None, cfg: RiskConfig
) -> int | None:
    """Largest size that keeps aggregate exposure inside its limit."""
    if portfolio is None:
        return None
    if candidate.max_loss <= 0:
        return None
    return max(0, int(headroom(portfolio, cfg) // candidate.max_loss))


def _event_key(market_state: MarketState) -> str | None:
    if market_state.event is None:
        return None
    e = market_state.event
    return f"{e.event_type}:{e.event_timestamp.date().isoformat()}"


def _cluster_exposure(
    candidate: StrategyCandidate, market_state: MarketState, portfolio: PortfolioState
) -> float:
    """Approximate existing exposure correlated with this candidate.

    Uses position *counts* scaled by the average exposure per position, because
    the portfolio snapshot carries counts by dimension rather than per-position
    dollar exposure.  Deliberately conservative: it counts each correlated
    dimension, so overlapping positions are counted more than once rather than
    less.
    """
    if portfolio.open_positions <= 0:
        return 0.0
    average = portfolio.gross_exposure / portfolio.open_positions
    correlated = portfolio.positions_by_symbol.get(
        candidate.symbol, 0
    ) + portfolio.positions_by_sector.get(market_state.sector, 0)
    key = _event_key(market_state)
    if key:
        correlated += portfolio.positions_by_event.get(key, 0)
    return average * correlated


__all__ = ["evaluate", "headroom", "max_contracts_by_exposure"]
