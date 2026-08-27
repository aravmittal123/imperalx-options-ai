"""End-to-end pipeline tests.

These run the whole deterministic loop — events, regime, volatility, chain,
candidates, scoring, selection, risk gate — against the offline synthetic
provider. No credentials, no network.

The demo flow from spec §51 is asserted here as three separate tests, because
all three outcomes are things the system is *supposed* to produce:
an approved trade, a ``NO_TRADE``, and a risk veto.
"""

from __future__ import annotations

from datetime import UTC, date, datetime

import pytest

from imperalx.config import load_config
from imperalx.data.base import build_provider
from imperalx.data.feature_store import FeatureStore
from imperalx.data.schemas import PortfolioState
from imperalx.logging import AuditLog
from imperalx.pipeline import ResearchPipeline
from imperalx.scoring.ranking import Decision

#: A date on which the synthetic AMZN world produces an approvable trade.
#: Fixed rather than searched so the test is fast and deterministic.
APPROVING_CASE = ("AMZN", date(2025, 1, 20))


def portfolio_at(asof: datetime, equity: float = 100_000.0, **kwargs) -> PortfolioState:
    return PortfolioState(
        asof=asof,
        equity=equity,
        cash=equity,
        peak_equity=kwargs.pop("peak_equity", equity),
        start_of_day_equity=kwargs.pop("start_of_day_equity", equity),
        **kwargs,
    )


@pytest.fixture(scope="module")
def pipeline_config():
    return load_config("backtest")


@pytest.fixture(scope="module")
def pipeline(pipeline_config, tmp_path_factory):
    provider = build_provider(pipeline_config)
    store = FeatureStore.in_memory()
    audit = AuditLog(tmp_path_factory.mktemp("audit") / "audit.jsonl")
    return ResearchPipeline(pipeline_config, provider, feature_store=store, audit=audit)


def run_at(pipeline, symbol: str, day: date, **portfolio_kwargs):
    asof = datetime.combine(day, datetime.min.time().replace(hour=16), tzinfo=UTC)
    return pipeline.run(symbol, asof, portfolio_at(asof, **portfolio_kwargs))


# ---------------------------------------------------------------------------
# The demo flow (spec §51)
# ---------------------------------------------------------------------------


class TestDemoFlow:
    def test_full_approval_path(self, pipeline) -> None:
        """Event -> regime -> volatility -> chain -> candidates -> score ->
        select -> risk APPROVE, with every stage populated."""
        symbol, day = APPROVING_CASE
        result = run_at(pipeline, symbol, day)

        assert result.outcome == "approved", result.summary()
        assert result.market_state is not None
        assert result.market_state.regime.label
        assert result.market_state.volatility.realized_volatility is not None
        assert result.market_state.volatility.implied_volatility is not None
        assert result.candidates, "no candidates were generated"
        assert result.selection is not None and result.selection.decision is Decision.SELECT
        assert result.risk_decision is not None and result.risk_decision.approved
        assert result.approved is not None
        assert result.approved.contracts >= 1
        assert result.is_tradeable

    def test_multiple_strategies_compete(self, pipeline) -> None:
        """The selector must be choosing between real alternatives, not rubber-
        stamping the only candidate."""
        symbol, day = APPROVING_CASE
        result = run_at(pipeline, symbol, day)
        strategies = {c.strategy for c in result.candidates}
        assert len(strategies) >= 2, f"only {strategies} competed"
        scores = [c.score for c in result.candidates]
        assert scores == sorted(scores, reverse=True), "candidates must be ranked"

    def test_no_trade_is_produced_somewhere_in_the_universe(self, pipeline) -> None:
        """Principle 4 in practice: the system declines far more often than it trades."""
        outcomes = []
        for symbol in ("SPY", "QQQ", "AAPL", "MSFT", "NVDA", "TSLA"):
            outcomes.append(run_at(pipeline, symbol, date(2025, 2, 14)).outcome)
        assert "no_trade" in outcomes, outcomes

    def test_risk_veto_path(self, pipeline) -> None:
        """A trade the selector chose, refused by the risk engine on exposure."""
        symbol, day = APPROVING_CASE
        asof = datetime.combine(day, datetime.min.time().replace(hour=16), tzinfo=UTC)
        constrained = portfolio_at(asof, open_positions=8, gross_exposure=15_000.0)
        result = pipeline.run(symbol, asof, constrained)

        assert result.outcome == "vetoed", result.summary()
        assert result.selection is not None and result.selection.is_trade
        assert result.risk_decision is not None and not result.risk_decision.approved
        assert result.approved is None, "a vetoed trade must not produce an approved candidate"
        assert result.risk_decision.max_position_size == 0

    def test_drawdown_halts_the_whole_universe(self, pipeline) -> None:
        """At the hard stop nothing trades, whatever the opportunity looks like."""
        symbol, day = APPROVING_CASE
        asof = datetime.combine(day, datetime.min.time().replace(hour=16), tzinfo=UTC)
        halted = PortfolioState(
            asof=asof,
            equity=88_000.0,
            cash=88_000.0,
            peak_equity=100_000.0,
            start_of_day_equity=88_000.0,
        )
        result = pipeline.run(symbol, asof, halted)
        assert result.outcome == "vetoed"
        assert any("drawdown" in r for r in result.risk_decision.reasons)


# ---------------------------------------------------------------------------
# Pipeline properties
# ---------------------------------------------------------------------------


class TestPipelineProperties:
    def test_is_deterministic(self, pipeline) -> None:
        """Same inputs, same decision — otherwise no result is reproducible."""
        symbol, day = APPROVING_CASE
        first = run_at(pipeline, symbol, day)
        second = run_at(pipeline, symbol, day)
        assert first.outcome == second.outcome
        assert len(first.candidates) == len(second.candidates)
        assert first.candidates[0].score == second.candidates[0].score

    def test_every_stage_writes_an_audit_entry(self, pipeline) -> None:
        symbol, day = APPROVING_CASE
        run_at(pipeline, symbol, day)
        stages = {entry["stage"] for entry in pipeline.audit.entries}
        for expected in (
            "pipeline_start",
            "event_scan",
            "regime",
            "market_state",
            "candidates_generated",
            "candidates_scored",
            "selection",
            "risk_decision",
        ):
            assert expected in stages, f"stage '{expected}' left no audit trail"

    def test_audit_entries_are_json_serialisable(self, pipeline) -> None:
        import json

        symbol, day = APPROVING_CASE
        run_at(pipeline, symbol, day)
        for entry in pipeline.audit.entries:
            json.dumps(entry, default=str)

    def test_candidate_numbers_come_from_the_chain(self, pipeline) -> None:
        """Spec §16/§24: no number on a candidate is invented."""
        symbol, day = APPROVING_CASE
        result = run_at(pipeline, symbol, day)
        chain_symbols = {c.symbol for c in result.market_state.chain.contracts}
        for candidate in result.candidates:
            assert candidate.max_loss > 0
            assert candidate.is_defined_risk
            for leg in candidate.legs:
                assert leg.symbol in chain_symbols
                assert leg.entry_price > 0

    def test_a_broken_strategy_does_not_kill_the_run(self, pipeline_config, monkeypatch) -> None:
        """One bad plugin degrades the run, it does not stop it — and the failure
        is recorded rather than swallowed."""
        provider = build_provider(pipeline_config)
        pipe = ResearchPipeline(pipeline_config, provider)

        broken = pipe.registry.get("long_straddle")
        monkeypatch.setattr(
            broken,
            "generate_candidates",
            lambda ctx: (_ for _ in ()).throw(RuntimeError("plugin exploded")),
        )
        symbol, day = APPROVING_CASE
        result = run_at(pipe, symbol, day)
        assert any("long_straddle" in e for e in result.errors)
        assert result.selection is not None, "the run continued despite the failure"

    def test_features_are_persisted_point_in_time(self, pipeline) -> None:
        symbol, day = APPROVING_CASE
        asof = datetime.combine(day, datetime.min.time().replace(hour=16), tzinfo=UTC)
        pipeline.run(symbol, asof, portfolio_at(asof))
        stored = pipeline.store.read_features(symbol, asof)
        assert stored is not None
        assert stored["symbol"] == symbol
        assert "regime" in stored and "realized_volatility" in stored

    def test_summary_is_json_safe(self, pipeline) -> None:
        import json

        symbol, day = APPROVING_CASE
        json.dumps(run_at(pipeline, symbol, day).summary(), default=str)


class TestUniverseScan:
    def test_scan_produces_a_mix_of_outcomes(self, pipeline) -> None:
        """A system that approves everything is not selecting; one that approves
        nothing is broken. Both failure modes are checked here."""
        outcomes: dict[str, int] = {}
        for symbol in ("SPY", "QQQ", "AAPL", "MSFT", "NVDA", "AMZN", "META", "GOOGL", "TSLA"):
            for day in (date(2025, 1, 20), date(2025, 3, 17), date(2025, 6, 16)):
                outcome = run_at(pipeline, symbol, day).outcome
                outcomes[outcome] = outcomes.get(outcome, 0) + 1

        total = sum(outcomes.values())
        assert total == 27
        assert outcomes.get("no_trade", 0) > 0, (
            "the system never declined — the gates are not working"
        )
        assert outcomes.get("approved", 0) > 0, (
            "the system never traded — nothing can pass the gates"
        )
        assert outcomes.get("approved", 0) < total, "the system approved everything"
        assert outcomes.get("error", 0) == 0, f"unexpected errors: {outcomes}"
