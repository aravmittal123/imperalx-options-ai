"""The agent graph (spec §22).

Wires the eight agents into a stateful workflow:

    events -> market_state -> regime -> volatility -> options
           -> strategy --(NO_TRADE)--> performance
           -> risk     --(VETO)------> performance
           -> execution -> performance

**LangGraph is used when installed, and is not required.**  A ``SequentialGraph``
fallback executes exactly the same nodes with exactly the same routing. That is
not a convenience: it is the clearest possible statement of where the logic
lives. If swapping the orchestration framework changed a single decision, the
logic would be in the framework — and it is not.

The tests assert both paths produce identical results.
"""

from __future__ import annotations

from collections.abc import Callable
from datetime import datetime
from typing import Any

from imperalx.agents.event_agent import EventAgent
from imperalx.agents.execution_agent import ExecutionAgent
from imperalx.agents.options_agent import OptionsAgent
from imperalx.agents.performance_agent import PerformanceAgent
from imperalx.agents.regime_agent import RegimeAgent
from imperalx.agents.risk_agent import RiskAgent
from imperalx.agents.strategy_agent import StrategyAgent
from imperalx.agents.volatility_agent import VolatilityAgent
from imperalx.config import AppConfig
from imperalx.data.base import DataProvider
from imperalx.data.feature_store import FeatureStore
from imperalx.execution.base import ExecutionProvider
from imperalx.llm.base import LLMProvider, build_llm
from imperalx.logging import AuditLog, NullAuditLog, get_logger
from imperalx.orchestration import routing
from imperalx.orchestration.nodes import agent_node, build_market_state_node
from imperalx.orchestration.state import TradingState, initial_state, summarize

log = get_logger("orchestration.graph")

Node = Callable[[TradingState], TradingState]


class SequentialGraph:
    """The reference executor: nodes in order, with the same conditional routes.

    Deliberately unclever. Its job is to make it obvious that the agent layer is
    orchestration and nothing more.
    """

    def __init__(self) -> None:
        self._nodes: list[tuple[str, Node]] = []
        self._routes: dict[str, Callable[[TradingState], str]] = {}
        self._targets: dict[tuple[str, str], str] = {}

    def add_node(self, name: str, fn: Node) -> None:
        self._nodes.append((name, fn))

    def add_conditional(
        self, name: str, router: Callable[[TradingState], str], targets: dict[str, str]
    ) -> None:
        self._routes[name] = router
        for verdict, target in targets.items():
            self._targets[(name, verdict)] = target

    def invoke(self, state: TradingState) -> TradingState:
        order = [name for name, _ in self._nodes]
        lookup = dict(self._nodes)
        index = 0

        while index < len(order):
            name = order[index]
            state = lookup[name](state)

            router = self._routes.get(name)
            if router is not None:
                verdict = router(state)
                target = self._targets.get((name, verdict))
                if target == "END":
                    log.debug("graph halted", node=name, verdict=verdict)
                    break
                if target is not None and target in order:
                    index = order.index(target)
                    continue
            index += 1

        return state


class TradingGraph:
    """Builds and runs the agent workflow."""

    def __init__(
        self,
        config: AppConfig,
        provider: DataProvider,
        *,
        execution_provider: ExecutionProvider | None = None,
        feature_store: FeatureStore | None = None,
        llm: LLMProvider | None = None,
        audit: AuditLog | None = None,
        execute: bool = False,
        use_langgraph: bool = True,
    ) -> None:
        self.config = config
        self.provider = provider
        self.audit = audit or NullAuditLog()
        self.llm = llm if llm is not None else build_llm(config)
        self.store = feature_store
        self.execute = execute

        self.agents = {
            "event": EventAgent(config, provider, self.llm, self.audit),
            "regime": RegimeAgent(config, self.llm, self.audit),
            "volatility": VolatilityAgent(config, self.llm, self.audit),
            "options": OptionsAgent(config, self.llm, self.audit),
            "strategy": StrategyAgent(config, feature_store, self.llm, self.audit),
            "risk": RiskAgent(config, audit=self.audit),
            "execution": ExecutionAgent(config, execution_provider, execute, self.llm, self.audit),
            "performance": PerformanceAgent(config, feature_store, self.llm, self.audit),
        }
        self._assert_single_writer()

        self.backend = "langgraph" if (use_langgraph and _langgraph_available()) else "sequential"
        self.graph = self._build()
        log.info("agent graph ready", backend=self.backend, agents=len(self.agents))

    # ---- construction ----------------------------------------------------

    def _assert_single_writer(self) -> None:
        """No two agents may claim the same state key.

        Shared mutable state with multiple writers is how an orchestration layer
        starts producing decisions nobody can trace back to a cause.
        """
        seen: dict[str, str] = {}
        for name, agent in self.agents.items():
            for key in agent.writes:
                if key in seen:
                    raise ValueError(
                        f"agents '{seen[key]}' and '{name}' both write state key '{key}'"
                    )
                seen[key] = name

    def _node_specs(self) -> list[tuple[str, Node]]:
        return [
            ("event", agent_node(self.agents["event"])),
            ("market_state", build_market_state_node(self.config, self.provider)),
            ("regime", agent_node(self.agents["regime"])),
            ("volatility", agent_node(self.agents["volatility"])),
            ("options", agent_node(self.agents["options"])),
            ("strategy", agent_node(self.agents["strategy"])),
            ("risk", agent_node(self.agents["risk"])),
            ("execution", agent_node(self.agents["execution"])),
            ("performance", agent_node(self.agents["performance"])),
        ]

    def _build(self) -> Any:
        if self.backend == "langgraph":
            return self._build_langgraph()
        return self._build_sequential()

    def _build_sequential(self) -> SequentialGraph:
        graph = SequentialGraph()
        for name, fn in self._node_specs():
            graph.add_node(name, fn)
        graph.add_conditional(
            "market_state",
            routing.after_market_state,
            {routing.CONTINUE: "regime", routing.STOP: "END"},
        )
        graph.add_conditional(
            "strategy",
            routing.after_strategy,
            {routing.CONTINUE: "risk", routing.SKIP_TO_REPORT: "performance"},
        )
        graph.add_conditional(
            "risk",
            routing.after_risk,
            {routing.CONTINUE: "execution", routing.SKIP_TO_REPORT: "performance"},
        )
        return graph

    def _build_langgraph(self) -> Any:  # pragma: no cover - exercised only when installed
        from langgraph.graph import END, StateGraph

        builder = StateGraph(dict)
        for name, fn in self._node_specs():
            builder.add_node(name, fn)

        builder.set_entry_point("event")
        builder.add_edge("event", "market_state")
        builder.add_conditional_edges(
            "market_state",
            routing.after_market_state,
            {routing.CONTINUE: "regime", routing.STOP: END},
        )
        builder.add_edge("regime", "volatility")
        builder.add_edge("volatility", "options")
        builder.add_edge("options", "strategy")
        builder.add_conditional_edges(
            "strategy",
            routing.after_strategy,
            {routing.CONTINUE: "risk", routing.SKIP_TO_REPORT: "performance"},
        )
        builder.add_conditional_edges(
            "risk",
            routing.after_risk,
            {routing.CONTINUE: "execution", routing.SKIP_TO_REPORT: "performance"},
        )
        builder.add_edge("execution", "performance")
        builder.add_edge("performance", END)
        return builder.compile()

    # ---- execution -------------------------------------------------------

    def run(self, symbol: str, asof: datetime, equity: float = 100_000.0) -> TradingState:
        state = initial_state(symbol, asof, equity)
        self.audit.record("graph_start", symbol=symbol, asof=asof.isoformat(), backend=self.backend)
        final: TradingState = self.graph.invoke(state)
        self.audit.record("graph_complete", **summarize(final))
        return final

    def describe(self) -> dict[str, Any]:
        """The graph's shape, for documentation and the dashboard."""
        return {
            "backend": self.backend,
            "nodes": [name for name, _ in self._node_specs()],
            "routes": routing.describe_routes(),
            "agents": {
                name: {"writes": list(agent.writes), "class": type(agent).__name__}
                for name, agent in self.agents.items()
            },
            "llm": self.llm.health_check(),
            "execute": self.execute,
        }


def _langgraph_available() -> bool:
    import importlib.util

    return importlib.util.find_spec("langgraph") is not None


__all__ = ["SequentialGraph", "TradingGraph"]
