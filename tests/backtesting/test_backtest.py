"""Backtesting tests: metrics, costs, portfolio accounting, and the look-ahead guard.

The look-ahead test is the one that protects every research result the project
will ever produce. If a strategy can see tomorrow's bar, every backtest number
is meaningless, and the failure is silent — the results just look good.
"""

from __future__ import annotations

from datetime import UTC, date, datetime

import pytest

from imperalx.backtesting import metrics as m
from imperalx.errors import InsufficientDataError
from imperalx.portfolio.portfolio import Portfolio
from imperalx.portfolio.positions import ExitReason, Position, PositionStatus


class TestMetrics:
    def test_win_rate(self) -> None:
        assert m.win_rate([1.0, -1.0, 2.0, -3.0]) == 0.5
        assert m.win_rate([]) is None

    def test_profit_factor(self) -> None:
        assert m.profit_factor([100.0, -50.0]) == pytest.approx(2.0)
        assert m.profit_factor([100.0, 50.0]) is None, "no losses must not report infinity"
        assert m.profit_factor([-10.0]) == pytest.approx(0.0)

    def test_max_drawdown(self) -> None:
        pct, dollars = m.max_drawdown([100.0, 120.0, 90.0, 110.0])
        assert pct == pytest.approx(0.25)  # 120 -> 90
        assert dollars == pytest.approx(30.0)

    def test_max_drawdown_of_a_rising_curve_is_zero(self) -> None:
        pct, dollars = m.max_drawdown([100.0, 110.0, 120.0])
        assert pct == 0.0 and dollars == 0.0

    def test_ratios_require_enough_observations(self) -> None:
        """A Sharpe from five data points is not a Sharpe."""
        assert m.sharpe_like([100.0, 101.0, 102.0]) is None
        assert m.sortino_like([100.0, 101.0, 102.0]) is None

    def test_ratios_compute_with_enough_data(self) -> None:
        equity = [100.0]
        for i in range(60):
            equity.append(equity[-1] * (1.01 if i % 3 else 0.99))
        assert m.sharpe_like(equity) is not None
        assert m.sortino_like(equity) is not None

    def test_annualisation_refuses_short_windows(self) -> None:
        """Annualising a two-week result is arithmetically valid and meaningless."""
        assert m.annualized_return(0.05, days=14) is None
        assert m.annualized_return(0.05, days=365) == pytest.approx(0.05, abs=0.001)

    def test_tail_loss_is_conditional_not_a_percentile(self) -> None:
        losses = [-100.0, -90.0, -80.0, -20.0, -10.0, -5.0, 50.0, 60.0]
        tail = m.tail_loss(losses, 95.0)
        assert tail is not None and tail <= -80.0

    def test_tail_loss_needs_a_sample(self) -> None:
        assert m.tail_loss([-1.0, -2.0]) is None

    def test_empty_result_is_reportable(self) -> None:
        """No trades is a real outcome the system can produce and must report."""
        empty = m.empty()
        assert empty.trades == 0
        assert empty.total_pnl == 0.0
        assert any("declined every opportunity" in c for c in empty.caveats)

    def test_thin_samples_attach_caveats(self) -> None:
        result = m.compute([10.0, -5.0, 3.0], [100.0, 101.0], initial_equity=100.0, days=30)
        assert any("trades" in c for c in result.caveats)
        assert any("market cycle" in c for c in result.caveats)

    def test_to_dict_is_json_safe(self) -> None:
        import json

        json.dumps(m.compute([1.0, -1.0], [100.0, 99.0], initial_equity=100.0, days=400).to_dict())


class TestPortfolio:
    def _position(self, symbol="TEST", strategy="s", cost=500.0, max_loss=500.0, day=1) -> Position:
        from imperalx.data.schemas import OptionRight, OrderSide
        from tests.conftest import make_leg

        return Position(
            position_id=f"p{symbol}{day}",
            symbol=symbol,
            strategy=strategy,
            legs=(make_leg(100.0, OptionRight.CALL, OrderSide.BUY, 5.0),),
            contracts=1,
            expiration=date(2025, 6, 20),
            entry_time=datetime(2025, 3, day, 16, tzinfo=UTC),
            entry_cost=cost,
            entry_fees=1.36,
            max_loss=max_loss,
            max_profit=1500.0,
            break_evens=(105.0,),
            underlying_entry=100.0,
            sector="technology",
            regime_label="neutral|normal|transitional|normal",
            mark_value=cost,
        )

    def test_opening_reduces_cash(self) -> None:
        pf = Portfolio(initial_equity=100_000.0)
        pf.open_position(self._position())
        assert pf.cash == pytest.approx(100_000.0 - 501.36)
        assert len(pf.open_positions) == 1

    def test_closing_restores_cash_and_books_pnl(self) -> None:
        pf = Portfolio(initial_equity=100_000.0)
        pf.open_position(self._position())
        pf.close_position(
            "pTEST1",
            datetime(2025, 3, 10, 16, tzinfo=UTC),
            700.0,
            1.36,
            ExitReason.PROFIT_TARGET,
            underlying_price=106.0,
        )
        assert pf.realized_pnl == pytest.approx(700.0 - 500.0 - 1.36 - 1.36)
        assert not pf.open_positions
        assert pf.closed[0].status is PositionStatus.CLOSED

    def test_exposure_is_the_sum_of_max_loss(self) -> None:
        """Not notional, not premium — the number the limits are written in."""
        pf = Portfolio(initial_equity=100_000.0)
        pf.open_position(self._position(day=1, max_loss=500.0))
        pf.open_position(self._position(symbol="OTHER", day=2, max_loss=300.0))
        assert pf.gross_exposure == pytest.approx(800.0)

    def test_state_reports_concentration_by_dimension(self) -> None:
        pf = Portfolio(initial_equity=100_000.0)
        pf.open_position(self._position(day=1))
        pf.open_position(self._position(symbol="OTHER", day=2))
        state = pf.state(datetime(2025, 3, 5, tzinfo=UTC))
        assert state.positions_by_symbol == {"TEST": 1, "OTHER": 1}
        assert state.positions_by_strategy == {"s": 2}
        assert state.positions_by_sector == {"technology": 2}

    def test_drawdown_tracks_the_high_water_mark(self) -> None:
        pf = Portfolio(initial_equity=100_000.0)
        pf.cash = 110_000.0
        pf.record_equity(datetime(2025, 3, 1, tzinfo=UTC))
        pf.cash = 99_000.0
        pf.record_equity(datetime(2025, 3, 2, tzinfo=UTC))
        assert pf.drawdown == pytest.approx((110_000 - 99_000) / 110_000)

    def test_duplicate_position_id_is_rejected(self) -> None:
        pf = Portfolio(initial_equity=100_000.0)
        pf.open_position(self._position())
        with pytest.raises(Exception, match="duplicate"):
            pf.open_position(self._position())

    def test_position_pnl_arithmetic(self) -> None:
        position = self._position(cost=500.0)
        position.close(
            datetime(2025, 3, 10, 16, tzinfo=UTC), 800.0, 1.36, ExitReason.PROFIT_TARGET, 108.0
        )
        assert position.realized_pnl == pytest.approx(800.0 - 500.0 - 1.36 - 1.36)
        assert position.return_on_risk == pytest.approx(position.pnl / 500.0)

    def test_closing_twice_raises(self) -> None:
        position = self._position()
        position.close(datetime(2025, 3, 10, tzinfo=UTC), 600.0, 1.0, ExitReason.TIME_EXIT)
        with pytest.raises(Exception, match="already closed"):
            position.close(datetime(2025, 3, 11, tzinfo=UTC), 600.0, 1.0, ExitReason.TIME_EXIT)

    def test_mark_to_market_uses_exit_side_prices(self, chain) -> None:
        """Longs mark at the bid, shorts at the ask — the price you would get."""
        from imperalx.data.schemas import OptionRight, OrderSide
        from tests.conftest import EXPIRATION, make_leg

        contract = next(c for c in chain.calls(EXPIRATION) if c.strike == 100.0)
        leg = make_leg(100.0, OptionRight.CALL, OrderSide.BUY, contract.quote.ask)
        position = Position(
            position_id="mark",
            symbol="TEST",
            strategy="s",
            legs=(leg,),
            contracts=1,
            expiration=EXPIRATION,
            entry_time=chain.asof,
            entry_cost=contract.quote.ask * 100,
            entry_fees=0.0,
            max_loss=contract.quote.ask * 100,
            max_profit=float("inf"),
            break_evens=(),
            underlying_entry=100.0,
        )
        value = position.mark_to_market(chain)
        assert value == pytest.approx(contract.quote.bid * 100)
        assert value < position.entry_cost, "marking at the bid must be below the ask paid"

    def test_mark_to_market_raises_on_a_missing_leg(self, chain) -> None:
        from imperalx.data.schemas import OptionRight, OrderSide
        from tests.conftest import EXPIRATION, make_leg

        position = Position(
            position_id="x",
            symbol="TEST",
            strategy="s",
            legs=(make_leg(999.0, OptionRight.CALL, OrderSide.BUY, 1.0),),
            contracts=1,
            expiration=EXPIRATION,
            entry_time=chain.asof,
            entry_cost=100.0,
            entry_fees=0.0,
            max_loss=100.0,
            max_profit=1.0,
            break_evens=(),
            underlying_entry=100.0,
        )
        with pytest.raises(Exception, match="cannot mark"):
            position.mark_to_market(chain)


class TestCosts:
    def test_entry_costs_more_than_mid(self, chain, config) -> None:
        from imperalx.backtesting.costs import cost_of
        from imperalx.data.schemas import OptionRight, OrderSide
        from tests.conftest import make_leg

        legs = [make_leg(100.0, OptionRight.CALL, OrderSide.BUY, 0.0)]
        cost = cost_of(legs, chain, 1, config.costs)
        assert cost.gross_cash > cost.reference_mid
        assert cost.fees > 0
        assert cost.slippage > 0

    def test_exit_reverses_every_leg(self, chain, config) -> None:
        """Round-trip friction is paid twice, on the adverse side both times."""
        from imperalx.backtesting.costs import cost_of, round_trip_cost
        from imperalx.data.schemas import OptionRight, OrderSide
        from tests.conftest import make_leg

        legs = [make_leg(100.0, OptionRight.CALL, OrderSide.BUY, 0.0)]
        entry = cost_of(legs, chain, 1, config.costs)
        exit_ = cost_of(legs, chain, 1, config.costs, closing=True)
        assert entry.gross_cash > 0 and exit_.gross_cash < 0
        summary = round_trip_cost(entry, exit_)
        assert summary["total_friction"] > 0

    def test_settlement_is_intrinsic(self) -> None:
        from imperalx.backtesting.costs import settlement_value
        from imperalx.data.schemas import OptionRight, OrderSide
        from tests.conftest import make_leg

        legs = [make_leg(100.0, OptionRight.CALL, OrderSide.BUY, 3.0)]
        assert settlement_value(legs, 1, 110.0) == pytest.approx(1000.0)
        assert settlement_value(legs, 1, 90.0) == pytest.approx(0.0)

    def test_costs_scale_with_contracts(self, chain, config) -> None:
        from imperalx.backtesting.costs import cost_of
        from imperalx.data.schemas import OptionRight, OrderSide
        from tests.conftest import make_leg

        legs = [make_leg(100.0, OptionRight.CALL, OrderSide.BUY, 0.0)]
        one = cost_of(legs, chain, 1, config.costs)
        five = cost_of(legs, chain, 5, config.costs)
        assert five.gross_cash == pytest.approx(one.gross_cash * 5)
        assert five.fees == pytest.approx(one.fees * 5)


class TestLookAheadGuard:
    """The protection every research result depends on."""

    def test_provider_never_returns_a_future_bar(self, provider) -> None:
        asof = date(2025, 3, 14)
        bars = provider.get_bars("SPY", date(2024, 1, 2), asof)
        assert bars
        assert all(bar.timestamp.date() <= asof for bar in bars)

    def test_point_in_time_accessor_is_strict(self, provider) -> None:
        asof = date(2025, 3, 14)
        window = provider.get_bars_through("SPY", asof, 60)
        assert len(window) == 60
        assert window[-1].timestamp.date() <= asof

    def test_insufficient_history_raises_rather_than_truncating(self, provider) -> None:
        """A short series returned silently would corrupt every statistic built
        on it, so the provider refuses instead."""
        with pytest.raises(InsufficientDataError):
            provider.get_bars_through("SPY", date(2022, 1, 5), 250)

    def test_chain_is_dated_at_asof(self, provider) -> None:
        asof = datetime(2025, 3, 14, 16, tzinfo=UTC)
        chain = provider.get_option_chain("SPY", asof)
        assert chain.asof == asof
        assert all(c.expiration > asof.date() for c in chain.contracts)

    def test_two_runs_produce_identical_data(self, provider) -> None:
        """Determinism: a backtest that is not reproducible is not evidence."""
        asof = datetime(2025, 3, 14, 16, tzinfo=UTC)
        first = provider.get_option_chain("QQQ", asof)
        second = provider.get_option_chain("QQQ", asof)
        assert len(first.contracts) == len(second.contracts)
        assert first.underlying_price == second.underlying_price


class TestExitRules:
    def test_walk_forward_windows_do_not_overlap_train_and_test(self) -> None:
        from imperalx.backtesting.engine import walk_forward_windows

        windows = walk_forward_windows(date(2024, 1, 1), date(2025, 12, 31), 180, 60)
        assert windows
        for train_start, train_end, test_start, test_end in windows:
            assert train_start < train_end < test_start < test_end
            assert test_start > train_end, "test data must begin after training ends"
