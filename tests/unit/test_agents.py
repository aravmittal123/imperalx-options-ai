"""Agent and orchestration tests.

The property these tests protect is the one the architecture claims: the agent
layer is orchestration, and deleting it would change no quantitative behaviour.
That is verified directly — the graph and the pipeline are run on the same
inputs and asserted to reach the same decision.
"""

from __future__ import annotations

from datetime import UTC, date, datetime

import pytest

from imperalx.config import load_config
from imperalx.data.base import build_provider
from imperalx.data.feature_store import FeatureStore
from imperalx.errors import LLMOutputError
from imperalx.llm.base import DisabledLLMProvider, assert_no_forbidden_fields, build_llm
from imperalx.orchestration import routing
from imperalx.orchestration.graph import SequentialGraph, TradingGraph
from imperalx.orchestration.state import initial_state, outcome_of, summarize
from imperalx.pipeline import ResearchPipeline

APPROVING_CASE = ("AMZN", date(2025, 1, 20))
NO_TRADE_CASE = ("SPY", date(2025, 2, 14))


def asof_of(day: date) -> datetime:
    return datetime.combine(day, datetime.min.time().replace(hour=16), tzinfo=UTC)


@pytest.fixture(scope="module")
def graph_config():
    return load_config("backtest")


@pytest.fixture(scope="module")
def graph(graph_config):
    return TradingGraph(
        graph_config, build_provider(graph_config), feature_store=FeatureStore.in_memory()
    )


class TestGraphStructure:
    def test_every_agent_is_wired(self, graph) -> None:
        expected = {
            "event",
            "regime",
            "volatility",
            "options",
            "strategy",
            "risk",
            "execution",
            "performance",
        }
        assert set(graph.agents) == expected

    def test_no_two_agents_write_the_same_key(self, graph) -> None:
        """Enforced in the constructor; asserted here so the guarantee is tested."""
        seen: dict[str, str] = {}
        for name, agent in graph.agents.items():
            for key in agent.writes:
                assert key not in seen, f"{name} and {seen[key]} both write '{key}'"
                seen[key] = name

    def test_risk_agent_has_no_llm(self, graph) -> None:
        """No model participates in a risk decision, by construction."""
        assert graph.agents["risk"].llm is None

    def test_describe_documents_the_routes(self, graph) -> None:
        described = graph.describe()
        assert described["nodes"][0] == "event"
        assert described["nodes"][-1] == "performance"
        assert "strategy" in described["routes"]


class TestRouting:
    def test_missing_market_state_stops_the_run(self) -> None:
        state = initial_state("TEST", asof_of(date(2025, 1, 2)))
        assert routing.after_market_state(state) == routing.STOP

    def test_no_trade_skips_to_reporting(self, config, market_state) -> None:
        from imperalx.scoring.ranking import StrategySelector

        state = initial_state("TEST", market_state.asof)
        state["selection"] = StrategySelector(config).select([], market_state)
        assert routing.after_strategy(state) == routing.SKIP_TO_REPORT

    def test_veto_skips_execution(self) -> None:
        from imperalx.risk.veto import RiskDecision

        state = initial_state("TEST", asof_of(date(2025, 1, 2)))
        state["risk_decision"] = RiskDecision(approved=False, reasons=("no",))
        assert routing.after_risk(state) == routing.SKIP_TO_REPORT


class TestGraphExecution:
    def test_approval_path_runs_every_node(self, graph) -> None:
        symbol, day = APPROVING_CASE
        state = graph.run(symbol, asof_of(day))
        assert outcome_of(state) == "approved", summarize(state)
        stages = {entry["stage"] for entry in state["audit_log"]}
        for agent in ("event", "regime", "volatility", "options", "strategy", "risk", "execution"):
            assert f"agent.{agent}" in stages

    def test_dry_run_is_not_reported_as_executed(self, graph) -> None:
        """A demo must never look like a live session."""
        symbol, day = APPROVING_CASE
        state = graph.run(symbol, asof_of(day))
        assert state["execution_result"]["submitted"] is False
        assert state["execution_result"]["mode"] == "dry_run"
        assert outcome_of(state) == "approved"

    def test_no_trade_short_circuits(self, graph) -> None:
        symbol, day = NO_TRADE_CASE
        state = graph.run(symbol, asof_of(day))
        assert outcome_of(state) == "no_trade"
        stages = {entry["stage"] for entry in state["audit_log"]}
        assert "agent.risk" not in stages, "the risk node ran on a NO_TRADE"
        assert "agent.execution" not in stages
        assert "agent.performance" in stages, "reporting must still happen"

    def test_summary_is_json_safe(self, graph) -> None:
        import json

        symbol, day = APPROVING_CASE
        json.dumps(summarize(graph.run(symbol, asof_of(day))), default=str)


class TestGraphMatchesPipeline:
    """The claim that the agent layer adds no logic, verified directly."""

    @pytest.mark.parametrize("case", [APPROVING_CASE, NO_TRADE_CASE])
    def test_same_decision_through_both_paths(self, graph_config, case) -> None:
        symbol, day = case
        asof = asof_of(day)

        provider = build_provider(graph_config)
        pipeline = ResearchPipeline(graph_config, provider)
        pipeline_result = pipeline.run(symbol, asof, _portfolio(asof))

        graph = TradingGraph(graph_config, build_provider(graph_config))
        graph_state = graph.run(symbol, asof)

        assert len(graph_state["candidates"]) == len(pipeline_result.candidates)

        graph_selection = graph_state.get("selection")
        assert (graph_selection is not None and graph_selection.is_trade) == (
            pipeline_result.selection is not None and pipeline_result.selection.is_trade
        )
        if graph_selection and graph_selection.selected and pipeline_result.selection:
            assert graph_selection.selected.strategy == pipeline_result.selection.selected.strategy
            assert graph_selection.selected.score == pytest.approx(
                pipeline_result.selection.selected.score
            )


def _portfolio(asof: datetime):
    from imperalx.data.schemas import PortfolioState

    return PortfolioState(
        asof=asof,
        equity=100_000.0,
        cash=100_000.0,
        peak_equity=100_000.0,
        start_of_day_equity=100_000.0,
    )


class TestSequentialGraph:
    def test_conditional_routing_can_halt(self) -> None:
        graph = SequentialGraph()
        visited: list[str] = []

        def make(name: str):
            def node(state):
                visited.append(name)
                return state

            return node

        for name in ("a", "b", "c"):
            graph.add_node(name, make(name))
        graph.add_conditional("a", lambda _s: "stop", {"stop": "END", "continue": "b"})
        graph.invoke(initial_state("T", asof_of(date(2025, 1, 2))))
        assert visited == ["a"]

    def test_conditional_routing_can_skip(self) -> None:
        graph = SequentialGraph()
        visited: list[str] = []

        def make(name: str):
            def node(state):
                visited.append(name)
                return state

            return node

        for name in ("a", "b", "c"):
            graph.add_node(name, make(name))
        graph.add_conditional("a", lambda _s: "skip", {"skip": "c"})
        graph.invoke(initial_state("T", asof_of(date(2025, 1, 2))))
        assert visited == ["a", "c"]


class TestLLMGuardrails:
    def test_disabled_provider_is_the_default_without_credentials(self, config) -> None:
        from imperalx.config import Secrets

        provider = build_llm(config, Secrets(openai_api_key=None))
        assert isinstance(provider, DisabledLLMProvider)
        assert not provider.available

    def test_forbidden_fields_are_rejected(self, config) -> None:
        """The guarantee that the LLM cannot author risk numbers, tested."""
        for field in ("max_loss", "max_profit", "break_even", "position_size", "risk_approved"):
            with pytest.raises(LLMOutputError, match="not permitted"):
                assert_no_forbidden_fields({field: 123}, config)

    def test_forbidden_fields_are_caught_when_nested(self, config) -> None:
        payload = {"analysis": {"details": [{"greeks": {"delta": 0.5}}]}}
        with pytest.raises(LLMOutputError, match="not permitted"):
            assert_no_forbidden_fields(payload, config)

    def test_ordinary_narration_passes(self, config) -> None:
        payload = {"headline": "IV is rich into earnings", "caveats": ["thin sample"]}
        assert assert_no_forbidden_fields(payload, config) == payload

    def test_narration_failure_never_breaks_a_run(self, graph_config) -> None:
        """A model outage must cost narration and nothing else."""
        from imperalx.agents.volatility_agent import VolatilityAgent
        from imperalx.errors import LLMError

        class Broken(DisabledLLMProvider):
            name = "broken"

            @property
            def available(self) -> bool:
                return True

            def complete(self, system, user, *, json_mode=False):
                raise LLMError("simulated outage")

        agent = VolatilityAgent(graph_config, Broken(graph_config))
        assert agent.narrate("decision_explanation", {"x": 1}) is None

    def test_every_prompt_forbids_the_numeric_fields(self) -> None:
        """The prompts are documentation, not enforcement — but they must agree
        with what the code enforces, or a reader is misled."""
        from imperalx.agents.narration import PROMPT_DIR

        prompts = list(PROMPT_DIR.glob("*.md"))
        assert prompts, "no prompt templates found"
        for path in prompts:
            text = path.read_text(encoding="utf-8")
            assert "max_loss" in text, f"{path.name} does not state the numeric prohibition"
            assert "never do" in text.lower()
