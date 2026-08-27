"""Paper-trading session tests.

The session is where a system stops being a decision engine and starts being a
trading system: it holds positions across time, and it has to be right about
them after a restart, after a data gap, and after a reconciliation failure.

Three properties get the most attention here, because getting any of them wrong
is silent:

* a restart **resumes** rather than starts over;
* a position that cannot be priced is never acted on;
* a reconciliation mismatch halts trading rather than auto-correcting.
"""

from __future__ import annotations

from datetime import UTC, date, datetime, timedelta

import pytest

from imperalx.config import Secrets, load_config
from imperalx.data.base import build_provider
from imperalx.data.feature_store import FeatureStore
from imperalx.execution import lifecycle
from imperalx.execution.session import PaperTradingSession
from imperalx.execution.simulator import PaperSimulatorExecutionProvider
from imperalx.portfolio.positions import ExitReason, Position

SYMBOLS = ["SPY", "QQQ", "AAPL", "AMZN", "META"]
START = date(2025, 1, 20)


@pytest.fixture
def session_config():
    # `marketable` so the simulator actually fills rather than resting.
    return load_config("backtest", overrides={"execution": {"limit_price_rule": "marketable"}})


@pytest.fixture
def broker(session_config):
    return PaperSimulatorExecutionProvider(
        session_config, Secrets(alpaca_paper=True), starting_equity=100_000.0
    )


@pytest.fixture
def session(session_config, broker):
    return PaperTradingSession(
        session_config,
        build_provider(session_config),
        broker,
        feature_store=FeatureStore.in_memory(),
        secrets=Secrets(alpaca_paper=True),
        dry_run=False,
    )


def asof_at(day: date) -> datetime:
    return datetime.combine(day, datetime.min.time().replace(hour=16), tzinfo=UTC)


def prime(broker, provider, asof: datetime, symbols=SYMBOLS) -> None:
    """Give the simulator the chains it needs to fill against."""
    broker.set_clock(asof)
    for symbol in symbols:
        try:
            broker.set_chain(provider.get_option_chain(symbol, asof))
        except Exception:  # noqa: BLE001 - a missing chain is a valid test condition
            continue


def run_cycles(session, broker, count: int, step_days: int = 7):
    reports = []
    for index in range(count):
        asof = asof_at(START + timedelta(days=step_days * index))
        prime(broker, session.data, asof)
        reports.append(session.cycle(SYMBOLS, asof))
    return reports


# ---------------------------------------------------------------------------
# The loop
# ---------------------------------------------------------------------------


class TestCycle:
    def test_one_cycle_decides_and_may_enter(self, session, broker) -> None:
        report = run_cycles(session, broker, 1)[0]
        assert report.decisions, "the cycle evaluated nothing"
        assert report.outcome_counts
        assert report.equity > 0
        assert not report.halted

    def test_positions_are_marked_on_later_cycles(self, session, broker) -> None:
        reports = run_cycles(session, broker, 3)
        assert reports[0].marked == 0, "nothing was open on the first cycle"
        if reports[0].opened:
            assert reports[1].marked > 0, "an open position was never marked"

    def test_exits_are_evaluated_before_entries(self, session, broker, monkeypatch) -> None:
        """Ordering matters: closing first frees the risk budget entries size
        against, and avoids a moment spent above the exposure limit."""
        order: list[str] = []
        original_manage = session._manage
        original_decide = session._decide

        def track_manage(*args, **kwargs):
            order.append("manage")
            return original_manage(*args, **kwargs)

        def track_decide(*args, **kwargs):
            order.append("decide")
            return original_decide(*args, **kwargs)

        monkeypatch.setattr(session, "_manage", track_manage)
        monkeypatch.setattr(session, "_decide", track_decide)
        run_cycles(session, broker, 1)
        assert order == ["manage", "decide"]

    def test_a_cycle_report_is_json_safe(self, session, broker) -> None:
        import json

        json.dumps(run_cycles(session, broker, 1)[0].to_dict(), default=str)

    def test_explain_is_readable(self, session, broker) -> None:
        text = run_cycles(session, broker, 1)[0].explain()
        assert "Cycle" in text and "equity" in text

    def test_the_same_symbol_is_not_opened_twice(self, session, broker) -> None:
        """One position per symbol; the risk engine limits it too, but the
        session must not even propose a duplicate."""
        run_cycles(session, broker, 3)
        symbols = [p.symbol for p in session.portfolio.open_positions]
        assert len(symbols) == len(set(symbols))

    def test_open_position_cap_is_respected(self, session, broker) -> None:
        run_cycles(session, broker, 6)
        assert len(session.portfolio.open_positions) <= session.config.risk.max_open_positions


class TestDryRun:
    def test_dry_run_submits_nothing(self, session_config, broker) -> None:
        store = FeatureStore.in_memory()
        session = PaperTradingSession(
            session_config,
            build_provider(session_config),
            broker,
            feature_store=store,
            secrets=Secrets(alpaca_paper=True),
            dry_run=True,
        )
        reports = run_cycles(session, broker, 2)
        assert all(not entry["submitted"] for report in reports for entry in report.opened)
        assert not broker.get_orders("all")

    def test_dry_run_persists_nothing(self, session_config, broker) -> None:
        """A dry run must not leave state a later live session would inherit."""
        store = FeatureStore.in_memory()
        session = PaperTradingSession(
            session_config,
            build_provider(session_config),
            broker,
            feature_store=store,
            secrets=Secrets(alpaca_paper=True),
            dry_run=True,
        )
        run_cycles(session, broker, 2)
        assert store.load_positions() == []


# ---------------------------------------------------------------------------
# Restart
# ---------------------------------------------------------------------------


class TestPersistence:
    def test_a_restart_resumes_rather_than_restarts(self, session_config, broker) -> None:
        """The most dangerous restart bug is the silent one: a session that
        forgets its positions sizes the next trade against an empty portfolio."""
        store = FeatureStore.in_memory()
        provider = build_provider(session_config)

        first = PaperTradingSession(
            session_config,
            provider,
            broker,
            feature_store=store,
            secrets=Secrets(alpaca_paper=True),
            dry_run=False,
        )
        run_cycles(first, broker, 2)
        expected = {p.position_id for p in first.portfolio.open_positions}
        if not expected:
            pytest.skip("no positions were opened in this window")

        second = PaperTradingSession(
            session_config,
            provider,
            broker,
            feature_store=store,
            secrets=Secrets(alpaca_paper=True),
            dry_run=False,
        )
        assert {p.position_id for p in second.portfolio.open_positions} == expected
        assert second.session_id == first.session_id

    def test_restored_positions_keep_their_legs_exactly(self, session_config, broker) -> None:
        """A position restored with subtly different legs would be marked and
        closed against the wrong contracts."""
        store = FeatureStore.in_memory()
        provider = build_provider(session_config)

        first = PaperTradingSession(
            session_config,
            provider,
            broker,
            feature_store=store,
            secrets=Secrets(alpaca_paper=True),
            dry_run=False,
        )
        run_cycles(first, broker, 2)
        if not first.portfolio.open_positions:
            pytest.skip("no positions were opened in this window")
        before = {p.position_id: p.legs for p in first.portfolio.open_positions}

        second = PaperTradingSession(
            session_config,
            provider,
            broker,
            feature_store=store,
            secrets=Secrets(alpaca_paper=True),
            dry_run=False,
        )
        for position in second.portfolio.open_positions:
            assert position.legs == before[position.position_id]

    def test_closed_positions_are_removed_from_persistence(self, session_config, broker) -> None:
        store = FeatureStore.in_memory()
        session = PaperTradingSession(
            session_config,
            build_provider(session_config),
            broker,
            feature_store=store,
            secrets=Secrets(alpaca_paper=True),
            dry_run=False,
        )
        reports = run_cycles(session, broker, 5)
        closed_ids = {entry["position_id"] for r in reports for entry in r.closed}
        persisted = {state["position_id"] for state in store.load_positions()}
        assert not (closed_ids & persisted), "a closed position is still persisted"

    def test_closed_positions_reach_the_trade_journal(self, session_config, broker) -> None:
        store = FeatureStore.in_memory()
        session = PaperTradingSession(
            session_config,
            build_provider(session_config),
            broker,
            feature_store=store,
            secrets=Secrets(alpaca_paper=True),
            dry_run=False,
        )
        reports = run_cycles(session, broker, 5)
        closed = sum(len(r.closed) for r in reports)
        if closed == 0:
            pytest.skip("no positions closed in this window")
        assert len(store.all_trades()) == closed


# ---------------------------------------------------------------------------
# Safety behaviours
# ---------------------------------------------------------------------------


class TestSafety:
    def test_reconciliation_failure_halts_trading(
        self, session_config, broker, monkeypatch
    ) -> None:
        """A mismatch is reported and stops the session. Auto-correcting would
        hide the bug that caused the drift."""
        from imperalx.execution.reconciliation import Discrepancy, ReconciliationReport

        session = PaperTradingSession(
            session_config,
            build_provider(session_config),
            broker,
            feature_store=FeatureStore.in_memory(),
            secrets=Secrets(alpaca_paper=True),
            dry_run=False,
        )
        monkeypatch.setattr(
            "imperalx.execution.session.reconcile",
            lambda portfolio, provider: ReconciliationReport(
                broker_positions=1,
                local_positions=0,
                discrepancies=[Discrepancy("missing_locally", "SPY250101C00500000", 0, 1)],
            ),
        )
        report = session.cycle(SYMBOLS, asof_at(START))
        assert report.halted
        assert not report.reconciled
        assert not report.opened, "the session traded despite a reconciliation mismatch"

    def test_drawdown_halt_stops_new_positions(self, session_config, broker) -> None:
        session = PaperTradingSession(
            session_config,
            build_provider(session_config),
            broker,
            feature_store=FeatureStore.in_memory(),
            secrets=Secrets(alpaca_paper=True),
            dry_run=False,
        )
        # Force the portfolio well past the hard stop.
        session.portfolio.peak_equity = 200_000.0
        report = session.cycle(SYMBOLS, asof_at(START))
        assert report.halted
        assert "drawdown" in report.halt_reason
        assert not report.opened

    def test_a_rule_based_exit_is_skipped_when_the_position_cannot_be_priced(
        self, session_config, broker, monkeypatch
    ) -> None:
        """Closing on a profit target or a stop requires knowing the P&L.

        Note the deliberate exception below: an *expired* position settles at
        intrinsic from the underlying price and needs no option quote, so
        settlement is allowed to proceed. Only the rule-based exits are gated.
        """
        session = PaperTradingSession(
            session_config,
            build_provider(session_config),
            broker,
            feature_store=FeatureStore.in_memory(),
            secrets=Secrets(alpaca_paper=True),
            dry_run=False,
        )
        run_cycles(session, broker, 1)
        if not session.portfolio.open_positions:
            pytest.skip("no positions were opened in this window")

        monkeypatch.setattr(
            "imperalx.execution.session.lifecycle.mark_position",
            lambda *args, **kwargs: None,
        )
        # 20 days on: past the time stop (hold_days x 3 = 15) but before the
        # ~30-DTE expirations, so the exit would be rule-based, not settlement.
        asof = asof_at(START + timedelta(days=20))
        prime(broker, session.data, asof)
        report = session.cycle(SYMBOLS, asof)

        assert report.unmarkable, "the position was priced after all"
        assert not report.closed, "a position was closed on an unknown P&L"

    def test_an_expired_position_still_settles_without_option_quotes(
        self, session_config, broker, monkeypatch
    ) -> None:
        """The other half of the rule: settlement needs only the underlying."""
        session = PaperTradingSession(
            session_config,
            build_provider(session_config),
            broker,
            feature_store=FeatureStore.in_memory(),
            secrets=Secrets(alpaca_paper=True),
            dry_run=False,
        )
        run_cycles(session, broker, 1)
        if not session.portfolio.open_positions:
            pytest.skip("no positions were opened in this window")

        monkeypatch.setattr(
            "imperalx.execution.session.lifecycle.mark_position",
            lambda *args, **kwargs: None,
        )
        asof = asof_at(START + timedelta(days=60))  # past every expiration
        prime(broker, session.data, asof)
        report = session.cycle(SYMBOLS, asof)

        assert report.closed, "expired positions were left open"
        assert all(entry["reason"] == "expiry" for entry in report.closed)

    def test_session_refuses_to_construct_outside_paper_mode(self, session_config, broker) -> None:
        from imperalx.errors import UnsafeModeError

        # `paper` config with ALPACA_PAPER=false: the enforcement must fire
        # before anything else in the constructor runs.
        unsafe = load_config("paper")
        with pytest.raises(UnsafeModeError):
            PaperTradingSession(
                unsafe,
                build_provider(session_config),
                broker,
                feature_store=FeatureStore.in_memory(),
                secrets=Secrets(alpaca_paper=False),
            )

    def test_entries_still_go_through_the_risk_gate(self, session, broker, monkeypatch) -> None:
        """Every entry reaches the broker via `submit_order`, which verifies the
        approval. Vetoing everything must therefore open nothing."""
        from imperalx.risk.veto import RiskDecision

        monkeypatch.setattr(
            "imperalx.risk.engine.RiskEngine.evaluate",
            lambda self, candidate, market_state, portfolio=None: RiskDecision(
                approved=False,
                reasons=("vetoed by the test",),
                strategy=candidate.strategy,
                symbol=candidate.symbol,
            ),
        )
        report = run_cycles(session, broker, 1)[0]
        assert not report.opened
        assert report.outcome_counts.get("vetoed", 0) > 0


# ---------------------------------------------------------------------------
# Shared lifecycle rules
# ---------------------------------------------------------------------------


class TestLifecycleRules:
    def _position(self, entry_day: date, max_loss: float = 1000.0) -> Position:
        from imperalx.data.schemas import OptionRight, OrderSide
        from tests.conftest import make_leg

        return Position(
            position_id="lc",
            symbol="TEST",
            strategy="s",
            legs=(make_leg(100.0, OptionRight.CALL, OrderSide.BUY, 10.0),),
            contracts=1,
            expiration=date(2025, 12, 19),
            entry_time=asof_at(entry_day),
            entry_cost=max_loss,
            entry_fees=0.0,
            max_loss=max_loss,
            max_profit=float("inf"),
            break_evens=(),
            underlying_entry=100.0,
            mark_value=max_loss,
        )

    def test_fixed_days_exits_on_schedule(self) -> None:
        position = self._position(START)
        rule = load_config(
            "backtest", overrides={"backtest": {"exit_rule": "fixed_days", "hold_days": 5}}
        )
        assert (
            lifecycle.exit_reason(position, asof_at(START + timedelta(days=3)), rule.backtest)
            is None
        )
        assert (
            lifecycle.exit_reason(position, asof_at(START + timedelta(days=5)), rule.backtest)
            is ExitReason.TIME_EXIT
        )

    def test_profit_target_and_stop(self) -> None:
        rule = load_config(
            "backtest",
            overrides={
                "backtest": {
                    "exit_rule": "target_or_stop",
                    "profit_target_pct": 0.6,
                    "stop_loss_pct": 0.5,
                    "hold_days": 5,
                }
            },
        ).backtest

        winner = self._position(START)
        winner.mark_value = winner.entry_cost + 700.0  # +70% of risk
        assert (
            lifecycle.exit_reason(winner, asof_at(START + timedelta(days=1)), rule)
            is ExitReason.PROFIT_TARGET
        )

        loser = self._position(START)
        loser.mark_value = loser.entry_cost - 600.0  # -60% of risk
        assert (
            lifecycle.exit_reason(loser, asof_at(START + timedelta(days=1)), rule)
            is ExitReason.STOP_LOSS
        )

        flat = self._position(START)
        assert lifecycle.exit_reason(flat, asof_at(START + timedelta(days=1)), rule) is None

    def test_target_or_stop_has_a_time_stop_underneath(self) -> None:
        """Without it, a position that reaches neither threshold drifts to
        expiry — which is not what "target or stop" means."""
        rule = load_config(
            "backtest",
            overrides={"backtest": {"exit_rule": "target_or_stop", "hold_days": 5}},
        ).backtest
        flat = self._position(START)
        assert (
            lifecycle.exit_reason(flat, asof_at(START + timedelta(days=16)), rule)
            is ExitReason.TIME_EXIT
        )

    def test_expiry_rule_holds_to_expiration(self) -> None:
        rule = load_config("backtest", overrides={"backtest": {"exit_rule": "expiry"}}).backtest
        assert (
            lifecycle.exit_reason(self._position(START), asof_at(START + timedelta(days=90)), rule)
            is None
        )

    def test_should_settle_at_expiration(self) -> None:
        position = self._position(START)
        assert not lifecycle.should_settle(position, asof_at(date(2025, 12, 18)))
        assert lifecycle.should_settle(position, asof_at(date(2025, 12, 19)))

    def test_unknown_exit_rule_raises(self) -> None:
        from imperalx.errors import CalculationError

        rule = load_config("backtest").backtest.model_copy(update={"exit_rule": "made_up"})
        with pytest.raises(CalculationError, match="unknown exit rule"):
            lifecycle.exit_reason(self._position(START), asof_at(START), rule)

    def test_describe_exit_reads_correctly_before_and_after_close(self) -> None:
        position = self._position(START)
        position.mark_value = position.entry_cost + 700.0
        open_text = lifecycle.describe_exit(position, ExitReason.PROFIT_TARGET, asof_at(START))
        assert "700" in open_text

        position.close(asof_at(START), position.entry_cost + 700.0, 0.0, ExitReason.PROFIT_TARGET)
        closed_text = lifecycle.describe_exit(position, ExitReason.PROFIT_TARGET, asof_at(START))
        assert "700" in closed_text


def test_backtester_and_session_share_one_exit_implementation() -> None:
    """The property the lifecycle module exists for: if these diverged, a
    strategy could exit differently in research and production, and the backtest
    would be measuring something the system does not do."""
    import inspect

    from imperalx.backtesting import engine

    source = inspect.getsource(engine)
    assert "lifecycle.exit_reason" in source
    assert "def _exit_reason" not in source, "the backtester has its own exit rule again"


def test_backtester_prices_positions_only_through_the_shared_path() -> None:
    """One pricing path, not two.

    `Portfolio.mark_all` prices from the day's chain alone. `lifecycle` falls
    back to per-contract quotes for legs that have drifted outside the chain's
    strike band — which is the common case for a position that has moved in our
    favour, and therefore exactly when the mark matters most. A backtester that
    called both would silently re-mark through the weaker one.
    """
    import inspect

    from imperalx.backtesting import engine

    source = inspect.getsource(engine)
    assert "lifecycle.mark_position" in source
    assert "mark_all(" not in source, "the backtester re-marks through the chain-only path"
