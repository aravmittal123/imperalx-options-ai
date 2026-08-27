"""The paper-trading session (spec §8, Phase 8).

`imperalx paper run` makes one decision and stops. That is useful for a demo and
useless as a trading system: nothing marks the positions it opened, nothing
closes them, and a restart forgets they exist — which means the risk engine
sizes the next trade against a portfolio it believes is empty.

This module is the loop that closes that gap. One `cycle()` does, in order:

1. **reconcile** local state against the broker, and refuse to trade on a
   disagreement;
2. **mark** every open position from live quotes;
3. **manage** — settle expiries, apply exit rules, submit closing orders;
4. **decide** — run the pipeline for symbols with room, through the risk gate;
5. **enter** what was approved;
6. **persist** everything, so a restart resumes rather than restarts.

Three properties worth stating, because each one is a decision:

**Exits are evaluated before entries.** A cycle that opened positions first could
breach the exposure limit against stale marks, then close something and end up
under the limit — having spent a moment above it. Closing first also frees the
risk budget the entry logic then sizes against.

**A reconciliation failure halts trading, it does not auto-correct.** Silently
rewriting local state to match the broker would hide the bug that caused the
drift. The session reports and stops; a human decides.

**The session never bypasses the risk gate.** Entries go through
`ExecutionProvider.submit_order`, which verifies the approval. Exits do not
consult the risk engine at all — *closing* a position reduces risk, and a gate
that could block an exit would be a gate that traps you in a losing trade.
"""

from __future__ import annotations

import uuid
from dataclasses import dataclass, field
from datetime import UTC, datetime
from typing import Any

from imperalx.config import AppConfig, Secrets, enforce_paper_mode
from imperalx.data.base import DataProvider
from imperalx.data.feature_store import FeatureStore
from imperalx.data.schemas import OptionChain
from imperalx.errors import ImperalXError
from imperalx.execution import lifecycle
from imperalx.execution.base import ExecutionProvider
from imperalx.execution.order_builder import build_closing_order, build_order, describe_order
from imperalx.execution.reconciliation import reconcile
from imperalx.logging import AuditLog, NullAuditLog, get_logger
from imperalx.pipeline import PipelineResult, ResearchPipeline
from imperalx.portfolio.portfolio import EquityPoint, Portfolio
from imperalx.portfolio.positions import ExitReason, Position
from imperalx.risk.veto import RiskDecision

log = get_logger("execution.session")

#: Key under which the equity curve is persisted, and how many points are kept.
#: The curve is the only record of what the account looked like *between*
#: trades; a journal of closed trades alone cannot show a drawdown that
#: recovered before anything was closed.
EQUITY_HISTORY_KEY = "equity_history"
EQUITY_HISTORY_LIMIT = 5000


@dataclass
class CycleReport:
    """What one cycle did. Everything a human needs to see, and nothing else."""

    session_id: str
    asof: datetime
    dry_run: bool

    reconciled: bool = True
    reconciliation_note: str = ""

    marked: int = 0
    unmarkable: list[str] = field(default_factory=list)

    closed: list[dict[str, Any]] = field(default_factory=list)
    opened: list[dict[str, Any]] = field(default_factory=list)

    decisions: list[dict[str, Any]] = field(default_factory=list)
    errors: list[str] = field(default_factory=list)

    equity: float = 0.0
    open_positions: int = 0
    realized_pnl: float = 0.0
    unrealized_pnl: float = 0.0
    drawdown: float = 0.0
    halted: bool = False
    halt_reason: str = ""

    @property
    def outcome_counts(self) -> dict[str, int]:
        counts: dict[str, int] = {}
        for decision in self.decisions:
            counts[decision["outcome"]] = counts.get(decision["outcome"], 0) + 1
        return counts

    def to_dict(self) -> dict[str, Any]:
        return {
            "session_id": self.session_id,
            "asof": self.asof.isoformat(),
            "dry_run": self.dry_run,
            "reconciled": self.reconciled,
            "reconciliation_note": self.reconciliation_note,
            "halted": self.halted,
            "halt_reason": self.halt_reason,
            "marked": self.marked,
            "unmarkable": self.unmarkable,
            "closed": self.closed,
            "opened": self.opened,
            "decisions": self.outcome_counts,
            "equity": round(self.equity, 2),
            "open_positions": self.open_positions,
            "realized_pnl": round(self.realized_pnl, 2),
            "unrealized_pnl": round(self.unrealized_pnl, 2),
            "drawdown": round(self.drawdown, 5),
            "errors": self.errors,
        }

    def explain(self) -> str:
        lines = [
            f"Cycle {self.asof:%Y-%m-%d %H:%M} "
            f"({'DRY RUN' if self.dry_run else 'LIVE PAPER'}) — session {self.session_id}",
        ]
        if self.halted:
            lines.append(f"  HALTED: {self.halt_reason}")
        if not self.reconciled:
            lines.append(f"  RECONCILIATION FAILED: {self.reconciliation_note}")
        lines.append(
            f"  marked {self.marked} position(s)"
            + (f", {len(self.unmarkable)} unmarkable" if self.unmarkable else "")
        )
        for entry in self.closed:
            lines.append(f"  CLOSED  {entry['description']}")
        for entry in self.opened:
            lines.append(f"  OPENED  {entry['description']}")
        counts = self.outcome_counts
        if counts:
            lines.append(f"  decisions: {counts}")
        lines.append(
            f"  equity ${self.equity:,.2f}  "
            f"realized ${self.realized_pnl:,.2f}  unrealized ${self.unrealized_pnl:,.2f}  "
            f"drawdown {self.drawdown:.2%}  open {self.open_positions}"
        )
        for error in self.errors[:5]:
            lines.append(f"  ! {error}")
        return "\n".join(lines)


class PaperTradingSession:
    """A restartable paper-trading loop."""

    def __init__(
        self,
        config: AppConfig,
        data_provider: DataProvider,
        execution_provider: ExecutionProvider,
        *,
        feature_store: FeatureStore,
        secrets: Secrets | None = None,
        audit: AuditLog | None = None,
        session_id: str | None = None,
        dry_run: bool = True,
    ) -> None:
        enforce_paper_mode(config, secrets or Secrets())
        self.config = config
        self.data = data_provider
        self.broker = execution_provider
        self.store = feature_store
        self.audit = audit or NullAuditLog()
        self.dry_run = dry_run

        self.session_id = session_id or self.store.get_state("session_id") or uuid.uuid4().hex[:12]
        self.store.set_state("session_id", self.session_id)

        self.pipeline = ResearchPipeline(
            config, data_provider, feature_store=feature_store, audit=self.audit
        )
        self.portfolio = self._restore_portfolio()
        log.info(
            "paper session ready",
            session_id=self.session_id,
            dry_run=dry_run,
            restored_positions=len(self.portfolio.open_positions),
            provider=self.broker.name,
        )

    # ---- state ------------------------------------------------------------

    def _restore_portfolio(self) -> Portfolio:
        """Rebuild the portfolio from persisted state plus the broker's equity.

        A session that forgot its positions would size the next trade against a
        portfolio it believes is empty — the most dangerous possible restart bug,
        because everything looks fine.
        """
        try:
            account = self.broker.get_account()
            equity = account.equity
        except ImperalXError as exc:
            log.warning("could not read account equity; using configured default", error=str(exc))
            equity = self.config.backtest.initial_equity

        portfolio = Portfolio(initial_equity=max(equity, 1.0))
        portfolio.peak_equity = float(self.store.get_state("peak_equity", equity) or equity)

        restored = 0
        for state in self.store.load_positions():
            try:
                portfolio.open_position(Position.from_state(state))
                restored += 1
            except (ImperalXError, KeyError, ValueError) as exc:
                log.error(
                    "could not restore a persisted position",
                    position_id=state.get("position_id"),
                    error=str(exc),
                )
        # `open_position` debits cash for each restore; the broker's equity
        # already reflects those positions, so reset cash to the broker's view.
        portfolio.cash = equity - portfolio.market_value
        portfolio.equity_curve = self._restore_equity_curve()
        if restored:
            log.info("restored positions", count=restored)
        return portfolio

    def _restore_equity_curve(self) -> list[EquityPoint]:
        """Reload the persisted equity curve so restarts do not reset the chart."""
        points: list[EquityPoint] = []
        for raw in self.store.get_state(EQUITY_HISTORY_KEY, []) or []:
            try:
                points.append(
                    EquityPoint(
                        timestamp=datetime.fromisoformat(raw["timestamp"]),
                        equity=float(raw["equity"]),
                        cash=float(raw["cash"]),
                        open_positions=int(raw["open_positions"]),
                        gross_exposure=float(raw["gross_exposure"]),
                        realized_pnl=float(raw["realized_pnl"]),
                        unrealized_pnl=float(raw["unrealized_pnl"]),
                        drawdown=float(raw["drawdown"]),
                    )
                )
            except (KeyError, TypeError, ValueError) as exc:
                # One malformed point is not worth losing the rest of the history.
                log.warning("skipping unreadable equity point", error=str(exc))
        return points

    def _persist(self) -> None:
        for position in self.portfolio.open_positions:
            self.store.save_position(position.position_id, position.to_state(), self.session_id)
        self.store.set_state("peak_equity", self.portfolio.peak_equity)
        self.store.set_state("last_cycle", datetime.now(tz=UTC).isoformat())
        self.store.set_state(
            EQUITY_HISTORY_KEY,
            [
                {
                    "timestamp": p.timestamp.isoformat(),
                    "equity": round(p.equity, 2),
                    "cash": round(p.cash, 2),
                    "open_positions": p.open_positions,
                    "gross_exposure": round(p.gross_exposure, 2),
                    "realized_pnl": round(p.realized_pnl, 2),
                    "unrealized_pnl": round(p.unrealized_pnl, 2),
                    "drawdown": round(p.drawdown, 5),
                }
                for p in self.portfolio.equity_curve[-EQUITY_HISTORY_LIMIT:]
            ],
        )

    # ---- the cycle --------------------------------------------------------

    def cycle(self, symbols: list[str] | None = None, asof: datetime | None = None) -> CycleReport:
        """Run one full cycle. Safe to call repeatedly."""
        now = asof or datetime.now(tz=UTC)
        universe = [s.upper() for s in (symbols or self.config.universe.symbols)]
        report = CycleReport(session_id=self.session_id, asof=now, dry_run=self.dry_run)
        self.audit.record(
            "session_cycle_start",
            session_id=self.session_id,
            asof=now.isoformat(),
            symbols=universe,
            dry_run=self.dry_run,
        )

        # 1. reconcile ------------------------------------------------------
        should_reconcile = self.config.execution.reconcile_on_start and not self.dry_run
        if should_reconcile and not self._reconcile(report):
            self._finalise(report)
            return report

        # 2. mark -----------------------------------------------------------
        chains = self._chains(
            universe + [p.symbol for p in self.portfolio.open_positions], now, report
        )
        self._mark(now, chains, report)

        # 3. manage exits ---------------------------------------------------
        self._manage(now, chains, report)

        # 4/5. decide and enter ---------------------------------------------
        if self._check_halt(report):
            self._finalise(report)
            return report
        self._decide(universe, now, report)

        # 6. persist --------------------------------------------------------
        self._finalise(report)
        return report

    # ---- steps ------------------------------------------------------------

    def _reconcile(self, report: CycleReport) -> bool:
        try:
            result = reconcile(self.portfolio, self.broker)
        except ImperalXError as exc:
            report.reconciled = False
            report.reconciliation_note = str(exc)
            report.errors.append(f"reconciliation failed: {exc}")
            return False

        report.reconciled = result.is_clean
        report.reconciliation_note = result.explain()
        self.audit.record("session_reconciliation", **result.to_dict())

        if not result.is_clean:
            report.halted = True
            report.halt_reason = (
                "local and broker position state disagree; refusing to trade until resolved"
            )
            log.error("reconciliation mismatch; halting", discrepancies=len(result.discrepancies))
        return result.is_clean

    def _chains(
        self, symbols: list[str], asof: datetime, report: CycleReport
    ) -> dict[str, OptionChain]:
        chains: dict[str, OptionChain] = {}
        for symbol in dict.fromkeys(symbols):
            try:
                chains[symbol] = self.data.get_option_chain(symbol, asof)
            except ImperalXError as exc:
                report.errors.append(f"{symbol}: chain unavailable ({exc.message})")
        return chains

    def _mark(self, asof: datetime, chains: dict[str, OptionChain], report: CycleReport) -> None:
        for position in self.portfolio.open_positions:
            if lifecycle.mark_position(position, self.data, asof, chains) is None:
                report.unmarkable.append(position.position_id)
                report.errors.append(
                    f"{position.position_id} ({position.symbol}): could not be priced; "
                    f"equity below is incomplete"
                )
            else:
                report.marked += 1
        self.portfolio.record_equity(asof)

    def _manage(self, asof: datetime, chains: dict[str, OptionChain], report: CycleReport) -> None:
        for position in list(self.portfolio.open_positions):
            if lifecycle.should_settle(position, asof):
                self._settle(position, asof, report)
                continue
            if position.position_id in report.unmarkable:
                continue  # never act on a position whose value is unknown

            reason = lifecycle.exit_reason(position, asof, self.config.backtest)
            if reason is not None:
                self._close(position, asof, chains, reason, report)

    def _settle(self, position: Position, asof: datetime, report: CycleReport) -> None:
        """An expired position settles at intrinsic; there is nothing to submit."""
        from imperalx.backtesting.costs import settlement_value

        try:
            underlying = self.data.get_underlying_price(position.symbol, asof)
        except ImperalXError as exc:
            report.errors.append(f"{position.position_id}: cannot settle ({exc.message})")
            return
        value = settlement_value(list(position.legs), position.contracts, underlying)
        self.portfolio.close_position(
            position.position_id, asof, value, 0.0, ExitReason.EXPIRY, underlying_price=underlying
        )
        self._record_close(position, ExitReason.EXPIRY, asof, report, submitted=False)

    def _close(
        self,
        position: Position,
        asof: datetime,
        chains: dict[str, OptionChain],
        reason: ExitReason,
        report: CycleReport,
    ) -> None:
        """Submit a closing order.

        Deliberately does **not** consult the risk engine. Closing a position
        reduces risk, and a gate that could block an exit would be a gate that
        traps you in a losing trade.
        """
        description = lifecycle.describe_exit(position, reason, asof)

        if self.dry_run:
            report.closed.append(
                {
                    "position_id": position.position_id,
                    "description": f"{description} [dry run]",
                    "reason": str(reason),
                    "submitted": False,
                    "pnl": round(position.unrealized_pnl, 2),
                }
            )
            log.info("dry run: would close", position=position.position_id, reason=str(reason))
            return

        order = build_closing_order(position, self.config)
        self._offer_quotes(position, asof, chains)
        try:
            execution = self.broker.submit_order(order, _exit_authorisation(position))
        except ImperalXError as exc:
            report.errors.append(f"{position.position_id}: close failed ({exc})")
            log.error("close order failed", position_id=position.position_id, error=str(exc))
            return

        proceeds = self._proceeds_from(execution, position)
        fees = _fees_for_close(position, self.config)
        underlying = chains.get(position.symbol)
        self.portfolio.close_position(
            position.position_id,
            asof,
            proceeds,
            fees,
            reason,
            underlying_price=underlying.underlying_price if underlying else None,
        )
        self._record_close(
            position, reason, asof, report, submitted=True, order_id=execution.order_id
        )

    def _record_close(
        self,
        position: Position,
        reason: ExitReason,
        asof: datetime,
        report: CycleReport,
        *,
        submitted: bool,
        order_id: str | None = None,
    ) -> None:
        entry = {
            "position_id": position.position_id,
            "description": lifecycle.describe_exit(position, reason, asof),
            "reason": str(reason),
            "submitted": submitted,
            "order_id": order_id,
            "pnl": round(position.pnl, 2),
        }
        report.closed.append(entry)
        self.audit.record("session_position_closed", session_id=self.session_id, **entry)
        self.store.remove_position(position.position_id)
        self._journal(position)

    def _check_halt(self, report: CycleReport) -> bool:
        """Ask the risk engine's drawdown rules whether to trade at all."""
        from imperalx.risk import drawdown

        status = drawdown.status(self.portfolio.state(report.asof), self.config.risk)
        if status.get("state") == "halted":
            report.halted = True
            report.halt_reason = (
                f"drawdown {status['drawdown']:.2%} is at or beyond the hard stop "
                f"{status['max_drawdown']:.2%}; no new positions"
            )
            log.warning("session halted by drawdown", **status)
            self.audit.record("session_halted", session_id=self.session_id, **status)
            return True
        return False

    def _decide(self, universe: list[str], asof: datetime, report: CycleReport) -> None:
        max_open = self.config.risk.max_open_positions
        for symbol in universe:
            if len(self.portfolio.open_positions) >= max_open:
                report.errors.append(
                    f"stopped evaluating at {symbol}: already holding {max_open} position(s)"
                )
                break
            if self.portfolio.has_position_in(symbol):
                continue

            try:
                result = self.pipeline.run(symbol, asof, self.portfolio.state(asof))
            except ImperalXError as exc:
                report.errors.append(f"{symbol}: pipeline error ({exc})")
                continue

            record = result.summary()
            report.decisions.append(record)

            if result.is_tradeable and result.approved is not None:
                self._enter(result, asof, report)

    def _enter(self, result: PipelineResult, asof: datetime, report: CycleReport) -> None:
        candidate = result.approved
        decision = result.risk_decision
        assert candidate is not None and decision is not None

        order = build_order(candidate, decision, self.config)
        description = describe_order(order)

        if self.dry_run:
            report.opened.append(
                {
                    "description": f"{description} [dry run]",
                    "submitted": False,
                    "strategy": candidate.strategy,
                    "symbol": candidate.symbol,
                }
            )
            log.info("dry run: would open", order=description)
            return

        try:
            execution = self.broker.submit_order(order, decision)
        except ImperalXError as exc:
            report.errors.append(f"{candidate.symbol}: entry failed ({exc})")
            log.error("entry order failed", symbol=candidate.symbol, error=str(exc))
            return

        cost = self._cost_from(execution, candidate)
        fees = _fees_for_open(candidate, self.config)
        market_state = result.market_state
        event_key = None
        if market_state is not None and market_state.event is not None:
            event = market_state.event
            event_key = f"{event.event_type}:{event.event_timestamp.date().isoformat()}"

        position = Position.from_candidate(
            candidate,
            asof,
            cost,
            fees,
            sector=market_state.sector if market_state else "unknown",
            event_key=event_key,
        )
        self.portfolio.open_position(position)
        self.store.save_position(position.position_id, position.to_state(), self.session_id)

        entry = {
            "description": description,
            "submitted": True,
            "order_id": execution.order_id,
            "position_id": position.position_id,
            "strategy": candidate.strategy,
            "symbol": candidate.symbol,
            "contracts": candidate.contracts,
        }
        report.opened.append(entry)
        self.audit.record("session_position_opened", session_id=self.session_id, **entry)

    def _finalise(self, report: CycleReport) -> None:
        # One observation per cycle, taken after exits and entries have settled,
        # so the curve reflects the account as it stands at the end of the cycle.
        self.portfolio.record_equity(report.asof)
        report.equity = self.portfolio.equity
        report.open_positions = len(self.portfolio.open_positions)
        report.realized_pnl = self.portfolio.realized_pnl
        report.unrealized_pnl = self.portfolio.unrealized_pnl
        report.drawdown = self.portfolio.drawdown
        if not self.dry_run:
            self._persist()
        self.audit.record("session_cycle_complete", **report.to_dict())
        log.info(
            "cycle complete",
            **{
                k: v
                for k, v in report.to_dict().items()
                if k in ("equity", "open_positions", "drawdown")
            },
        )

    # ---- helpers ----------------------------------------------------------

    def _offer_quotes(
        self, position: Position, asof: datetime, chains: dict[str, OptionChain]
    ) -> None:
        """Give a simulator the quotes for legs it may not otherwise hold.

        A real broker can fill any listed contract, so this is a no-op for the
        Alpaca providers. The in-process simulator only knows what it has been
        handed, and a closing order routinely references strikes outside the
        current chain's band.
        """
        register = getattr(self.broker, "set_contracts", None)
        if not callable(register):
            return
        quotes = lifecycle.leg_quotes(position, self.data, asof, chains)
        if quotes:
            register(quotes.values())

    def _proceeds_from(self, execution: Any, position: Position) -> float:
        """Dollar proceeds from a closing fill, falling back to the mark."""
        price = getattr(execution, "filled_avg_price", None)
        if price is None:
            return position.mark_value
        multiplier = position.legs[0].multiplier if position.legs else 100
        # A closing order reverses every leg, so a long structure fills at a
        # negative net price; the proceeds are its magnitude.
        return abs(float(price)) * position.contracts * multiplier

    def _cost_from(self, execution: Any, candidate: Any) -> float:
        price = getattr(execution, "filled_avg_price", None)
        if price is None:
            return candidate.net_debit * candidate.contracts
        multiplier = self.config.strategies_runtime.contract_multiplier
        return float(price) * candidate.contracts * multiplier

    def _journal(self, position: Position) -> None:
        parts = (position.regime_label or "|||").split("|")
        actual_move = None
        if position.underlying_exit and position.underlying_entry:
            actual_move = (
                position.underlying_exit - position.underlying_entry
            ) / position.underlying_entry
        self.store.record_trade(
            {
                "trade_id": position.position_id,
                "run_id": self.session_id,
                "symbol": position.symbol,
                "strategy": position.strategy,
                "regime_label": position.regime_label,
                "trend": parts[0] if len(parts) > 0 else None,
                "volatility_regime": parts[1] if len(parts) > 1 else None,
                "market_condition": parts[2] if len(parts) > 2 else None,
                "event_regime": parts[3] if len(parts) > 3 else None,
                "entry_time": position.entry_time,
                "exit_time": position.exit_time,
                "contracts": position.contracts,
                "entry_cost": position.entry_cost,
                "exit_value": position.exit_value,
                "fees": position.entry_fees + position.exit_fees,
                "pnl": position.pnl,
                "max_loss": position.max_loss,
                "predicted_move": position.predicted_move_pct,
                "actual_move": actual_move,
                "predicted_iv": position.predicted_iv,
                "strategy_score": position.strategy_score,
                "confidence": position.confidence,
                "risk_approved": True,
                "exit_reason": str(position.exit_reason) if position.exit_reason else None,
                "payload": position.to_dict(),
            }
        )

    # ---- reporting --------------------------------------------------------

    def status(self) -> dict[str, Any]:
        """Current session state, for the CLI and the dashboard."""
        return {
            "session_id": self.session_id,
            "dry_run": self.dry_run,
            "provider": self.broker.name,
            "portfolio": self.portfolio.summary(),
            "positions": self.portfolio.positions_table(),
            "last_cycle": self.store.get_state("last_cycle"),
            "equity_points": len(self.portfolio.equity_curve),
        }


def _exit_authorisation(position: Position) -> RiskDecision:
    """A synthetic approval covering an exit.

    Every path to the broker requires a `RiskDecision` — that is the invariant
    that makes the gate unbypassable. Closing a position is not a risk decision
    (it *reduces* risk), so the session constructs an approval sized exactly to
    the position being closed. It cannot authorise anything else: the size is the
    position's own, and the order builder emits closing intents only.
    """
    return RiskDecision(
        approved=True,
        reasons=("closing an existing position; exits are not gated",),
        risk_score=1.0,
        max_position_size=position.contracts,
        strategy=position.strategy,
        symbol=position.symbol,
        candidate_id=position.candidate_id,
    )


def _fees_for_open(candidate: Any, config: AppConfig) -> float:
    from imperalx.options.quotes import fees_for

    return fees_for(candidate.leg_count * candidate.contracts, config.costs)


def _fees_for_close(position: Position, config: AppConfig) -> float:
    from imperalx.options.quotes import fees_for

    return fees_for(len(position.legs) * position.contracts, config.costs)


def build_session(
    config: AppConfig,
    *,
    secrets: Secrets | None = None,
    dry_run: bool = True,
    audit: AuditLog | None = None,
) -> PaperTradingSession:
    """Construct a session from configuration."""
    from imperalx.data.base import build_provider as build_data
    from imperalx.execution.base import build_provider as build_execution

    sec = secrets or Secrets()
    enforce_paper_mode(config, sec)
    data = build_data(config, sec)
    broker = build_execution(config, sec)
    store = FeatureStore(config.runtime.feature_store)
    return PaperTradingSession(
        config, data, broker, feature_store=store, secrets=sec, audit=audit, dry_run=dry_run
    )


__all__ = ["CycleReport", "PaperTradingSession", "build_session"]
