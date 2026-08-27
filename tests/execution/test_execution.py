"""Execution-layer tests (spec §35: use mock/simulator providers, never real credentials).

The tests that matter most here are the ones proving the risk gate cannot be
bypassed. :meth:`ExecutionProvider.submit_order` is a template method that calls
``assert_approved`` before delegating to ``_submit``, so a subclass physically
cannot reach the broker without an approval — and there is a test that a
subclass trying to do so still fails.
"""

from __future__ import annotations

import dataclasses

import pytest

from imperalx.config import Secrets, load_config
from imperalx.data.schemas import OptionRight, OrderSide
from imperalx.errors import ExecutionError, OrderRejectedError, RiskVetoError
from imperalx.execution.base import ExecutionResult, OrderRequest, OrderStatus
from imperalx.execution.order_builder import (
    build_order,
    describe_order,
    deterministic_client_order_id,
)
from imperalx.execution.simulator import PaperSimulatorExecutionProvider
from imperalx.risk.veto import RiskDecision


@pytest.fixture
def simulator(config, chain):
    sim = PaperSimulatorExecutionProvider(config, Secrets(alpaca_paper=True))
    sim.set_chain(chain)
    return sim


@pytest.fixture
def approval():
    return RiskDecision(
        approved=True,
        max_position_size=3,
        risk_score=0.8,
        strategy="bull_call_spread",
        symbol="TEST",
    )


@pytest.fixture
def rejection():
    return RiskDecision(
        approved=False, reasons=("exposure limit",), strategy="bull_call_spread", symbol="TEST"
    )


# ---------------------------------------------------------------------------
# The gate
# ---------------------------------------------------------------------------


class TestRiskGateCannotBeBypassed:
    def test_a_rejected_trade_never_reaches_the_broker(
        self, simulator, vertical_candidate, config, rejection
    ) -> None:
        """The invariant the whole architecture rests on."""
        approval = RiskDecision(approved=True, max_position_size=1, strategy="x", symbol="TEST")
        order = build_order(vertical_candidate, approval, config)
        with pytest.raises(RiskVetoError, match="rejected"):
            simulator.submit_order(order, rejection)
        assert not simulator.get_orders("all")

    def test_a_missing_decision_is_treated_as_a_rejection(
        self, simulator, vertical_candidate, config
    ) -> None:
        approval = RiskDecision(approved=True, max_position_size=1, strategy="x", symbol="TEST")
        order = build_order(vertical_candidate, approval, config)
        with pytest.raises(RiskVetoError, match="no risk decision"):
            simulator.submit_order(order, None)

    def test_size_beyond_the_authorised_amount_is_refused(
        self, simulator, vertical_candidate, config, approval
    ) -> None:
        order = build_order(vertical_candidate.with_size(3), approval, config)
        oversized = dataclasses.replace(order, quantity=99)
        with pytest.raises(ExecutionError, match="exceeds the size"):
            simulator.submit_order(oversized, approval)

    def test_a_subclass_cannot_skip_the_gate(self, config, chain, rejection) -> None:
        """Overriding ``_submit`` does not open a back door: the check lives in
        ``submit_order``, which subclasses do not override."""

        class Sneaky(PaperSimulatorExecutionProvider):
            name = "sneaky"

            def _submit(self, request: OrderRequest) -> ExecutionResult:
                return ExecutionResult(
                    accepted=True,
                    status=OrderStatus.FILLED,
                    order_id="bypassed",
                    client_order_id=request.client_order_id,
                    filled_quantity=999,
                )

        sneaky = Sneaky(config, Secrets(alpaca_paper=True))
        sneaky.set_chain(chain)
        request = OrderRequest(
            symbol="TEST",
            legs=(),
            quantity=1,
            order_type="limit",
            limit_price=1.0,
            time_in_force="day",
            client_order_id="x",
        )
        with pytest.raises(RiskVetoError):
            sneaky.submit_order(request, rejection)

    def test_a_cancelled_order_builder_refuses_a_rejection(
        self, vertical_candidate, config, rejection
    ) -> None:
        with pytest.raises(ExecutionError, match="rejected risk decision"):
            build_order(vertical_candidate, rejection, config)


# ---------------------------------------------------------------------------
# Order construction
# ---------------------------------------------------------------------------


class TestOrderBuilder:
    def test_builds_a_multileg_order(self, vertical_candidate, config, approval) -> None:
        order = build_order(vertical_candidate.with_size(2), approval, config)
        assert order.order_class == "mleg"
        assert order.quantity == 2
        assert len(order.legs) == 2
        assert order.limit_price is not None

    def test_single_leg_uses_the_simple_order_class(self, config, approval, regime_state) -> None:
        from imperalx.strategies.models import build_candidate
        from tests.conftest import make_leg

        legs = [make_leg(100.0, OptionRight.CALL, OrderSide.BUY, 3.0)]
        candidate = build_candidate(
            strategy="single",
            symbol="TEST",
            asof=regime_state.asof,
            expiration=legs[0].expiration,
            direction="bullish",
            legs=legs,
            spot=100.0,
            regime=regime_state,
        )
        assert build_order(candidate, approval, config).order_class == "simple"

    def test_leg_ratios_are_reduced(self, config, approval, regime_state) -> None:
        """A 2-contract condor is qty=2 with 1:1:1:1 ratios, not four qty-2 legs.
        Getting this wrong silently doubles the position."""
        from imperalx.strategies.models import build_candidate
        from tests.conftest import make_leg

        legs = [
            make_leg(95.0, OptionRight.PUT, OrderSide.BUY, 0.5, quantity=2),
            make_leg(98.0, OptionRight.PUT, OrderSide.SELL, 1.5, quantity=2),
        ]
        candidate = build_candidate(
            strategy="ratio_test",
            symbol="TEST",
            asof=regime_state.asof,
            expiration=legs[0].expiration,
            direction="neutral",
            legs=legs,
            spot=100.0,
            regime=regime_state,
        )
        order = build_order(candidate, approval, config)
        assert [leg.quantity for leg in order.legs] == [1, 1]

    def test_size_is_the_minimum_of_proposal_and_authorisation(
        self, vertical_candidate, config
    ) -> None:
        decision = RiskDecision(approved=True, max_position_size=2, strategy="x", symbol="TEST")
        order = build_order(vertical_candidate.with_size(10), decision, config)
        assert order.quantity == 2

    def test_client_order_ids_are_deterministic(self, vertical_candidate) -> None:
        """A retry after a timeout must not open a second position."""
        first = deterministic_client_order_id(vertical_candidate, 2)
        second = deterministic_client_order_id(vertical_candidate, 2)
        assert first == second
        assert deterministic_client_order_id(vertical_candidate, 3) != first
        assert deterministic_client_order_id(vertical_candidate, 2, closing=True) != first

    def test_limit_price_rules_differ(self, vertical_candidate, config, approval) -> None:
        mid_config = load_config("backtest", overrides={"execution": {"limit_price_rule": "mid"}})
        edge_config = load_config(
            "backtest",
            overrides={"execution": {"limit_price_rule": "mid_plus_edge", "limit_edge_ticks": 5}},
        )
        mid = build_order(vertical_candidate, approval, mid_config).limit_price
        edge = build_order(vertical_candidate, approval, edge_config).limit_price
        assert mid is not None and edge is not None
        assert edge > mid, "mid_plus_edge should pay up on a debit"

    def test_too_many_legs_is_refused(self, config, approval, regime_state) -> None:
        from imperalx.strategies.models import build_candidate
        from tests.conftest import make_leg

        legs = [make_leg(90.0 + i * 5, OptionRight.CALL, OrderSide.BUY, 1.0) for i in range(5)]
        candidate = build_candidate(
            strategy="too_many",
            symbol="TEST",
            asof=regime_state.asof,
            expiration=legs[0].expiration,
            direction="neutral",
            legs=legs,
            spot=100.0,
            regime=regime_state,
        )
        with pytest.raises(ExecutionError, match="multi-leg limit"):
            build_order(candidate, approval, config)

    def test_describe_order_is_human_readable(self, vertical_candidate, config, approval) -> None:
        text = describe_order(build_order(vertical_candidate, approval, config))
        assert "bull_call_spread" in text and "TEST" in text


# ---------------------------------------------------------------------------
# Simulator
# ---------------------------------------------------------------------------


class TestSimulator:
    def test_fills_an_approved_order(self, simulator, chain_vertical_candidate, approval) -> None:
        marketable = load_config(
            "backtest", overrides={"execution": {"limit_price_rule": "marketable"}}
        )
        order = build_order(chain_vertical_candidate, approval, marketable)
        result = simulator.submit_order(order, approval)
        assert result.accepted
        assert result.status is OrderStatus.FILLED
        assert result.filled_quantity == order.quantity

    def test_an_unmarketable_limit_rests_instead_of_filling(
        self, simulator, chain_vertical_candidate, approval
    ) -> None:
        """A limit far from the market is accepted, not filled — and the result
        says so rather than silently reporting success."""
        stingy = load_config(
            "backtest",
            overrides={
                "execution": {"limit_price_rule": "mid_plus_edge", "limit_edge_ticks": -200}
            },
        )
        result = simulator.submit_order(
            build_order(chain_vertical_candidate, approval, stingy), approval
        )
        assert result.accepted
        assert result.status is OrderStatus.ACCEPTED
        assert result.filled_quantity == 0
        assert "resting" in result.message

    def test_duplicate_client_order_id_is_rejected(
        self, simulator, chain_vertical_candidate, approval
    ) -> None:
        """Idempotency: the same intent submitted twice does not open two positions."""
        marketable = load_config(
            "backtest", overrides={"execution": {"limit_price_rule": "marketable"}}
        )
        order = build_order(chain_vertical_candidate, approval, marketable)
        simulator.submit_order(order, approval)
        with pytest.raises(OrderRejectedError, match="duplicate"):
            simulator.submit_order(order, approval)

    def test_unquoted_leg_is_rejected(self, config, vertical_candidate, approval, chain) -> None:
        sim = PaperSimulatorExecutionProvider(config, Secrets(alpaca_paper=True))
        stripped = tuple(c.model_copy(update={"quote": None}) for c in chain.contracts)
        sim.set_chain(chain.model_copy(update={"contracts": stripped}))
        order = build_order(vertical_candidate, approval, config)
        with pytest.raises(OrderRejectedError, match="two-sided quote"):
            sim.submit_order(order, approval)

    def test_missing_quotes_are_rejected(self, config, vertical_candidate, approval) -> None:
        sim = PaperSimulatorExecutionProvider(config, Secrets(alpaca_paper=True))
        order = build_order(vertical_candidate, approval, config)
        with pytest.raises(OrderRejectedError, match="no quotes"):
            sim.submit_order(order, approval)

    def test_individually_registered_contracts_can_fill(
        self, config, chain, chain_vertical_candidate, approval
    ) -> None:
        """A closing order references strikes outside the current chain's band,
        so the simulator must be able to fill from contracts handed to it
        directly rather than only from a whole chain."""
        sim = PaperSimulatorExecutionProvider(config, Secrets(alpaca_paper=True))
        marketable = load_config(
            "backtest", overrides={"execution": {"limit_price_rule": "marketable"}}
        )
        order = build_order(chain_vertical_candidate, approval, marketable)

        needed = [c for c in chain.contracts if c.symbol in {leg.symbol for leg in order.legs}]
        sim.set_contracts(needed)

        result = sim.submit_order(order, approval)
        assert result.status is OrderStatus.FILLED

    def test_dry_run_submits_nothing(self, vertical_candidate, chain, approval) -> None:
        dry = load_config("backtest", overrides={"execution": {"dry_run": True}})
        sim = PaperSimulatorExecutionProvider(dry, Secrets(alpaca_paper=True))
        sim.set_chain(chain)
        result = sim.submit_order(build_order(vertical_candidate, approval, dry), approval)
        assert not result.accepted
        assert "dry_run" in result.message
        assert not sim.get_orders("all")

    def test_account_is_always_paper(self, simulator) -> None:
        assert simulator.get_account().paper is True

    def test_health_check_states_its_limitations(self, simulator) -> None:
        health = simulator.health_check()
        assert health["status"] == "ok"
        assert "partial fills" in str(health["note"])


class TestOrderStatus:
    def test_terminal_states(self) -> None:
        assert OrderStatus.FILLED.is_terminal and OrderStatus.FILLED.is_success
        assert OrderStatus.REJECTED.is_terminal and not OrderStatus.REJECTED.is_success
        assert not OrderStatus.ACCEPTED.is_terminal


class TestProviderInterchangeability:
    def test_every_provider_implements_the_same_interface(self) -> None:
        """API, MCP, CLI and simulator must be substitutable (spec §25)."""
        from imperalx.execution.alpaca_api import AlpacaAPIExecutionProvider
        from imperalx.execution.alpaca_cli import AlpacaCLIExecutionProvider
        from imperalx.execution.alpaca_mcp import AlpacaMCPExecutionProvider
        from imperalx.execution.base import ExecutionProvider

        for cls in (
            AlpacaAPIExecutionProvider,
            AlpacaMCPExecutionProvider,
            AlpacaCLIExecutionProvider,
            PaperSimulatorExecutionProvider,
        ):
            assert issubclass(cls, ExecutionProvider)
            for method in (
                "get_account",
                "get_positions",
                "get_orders",
                "get_order",
                "cancel_order",
                "_submit",
            ):
                assert callable(getattr(cls, method))
            # None of them override the gated entry point.
            assert cls.submit_order is ExecutionProvider.submit_order

    def test_factory_resolves_the_simulator(self, config) -> None:
        from imperalx.execution.base import build_provider

        provider = build_provider(config, Secrets(alpaca_paper=True))
        assert isinstance(provider, PaperSimulatorExecutionProvider)


class TestReconciliation:
    def test_clean_when_nothing_is_open(self, simulator) -> None:
        from imperalx.execution.reconciliation import reconcile
        from imperalx.portfolio.portfolio import Portfolio

        report = reconcile(Portfolio(initial_equity=100_000.0), simulator)
        assert report.is_clean

    def test_detects_a_broker_position_we_do_not_know_about(
        self, simulator, chain_vertical_candidate, approval
    ) -> None:
        from imperalx.execution.reconciliation import assert_clean, reconcile
        from imperalx.portfolio.portfolio import Portfolio

        marketable = load_config(
            "backtest", overrides={"execution": {"limit_price_rule": "marketable"}}
        )
        simulator.submit_order(
            build_order(chain_vertical_candidate, approval, marketable), approval
        )

        report = reconcile(Portfolio(initial_equity=100_000.0), simulator)
        assert not report.is_clean
        assert any(d.kind == "missing_locally" for d in report.discrepancies)
        with pytest.raises(Exception, match="disagree"):
            assert_clean(report)
