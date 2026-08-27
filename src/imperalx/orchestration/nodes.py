"""Graph nodes: thin adapters from agents to the shared state.

Each node calls one agent and merges what it returns. Merging is explicit rather
than a blanket ``state.update()``, so a node cannot accidentally overwrite a key
it does not own — the single-writer property the state module documents.
"""

from __future__ import annotations

from datetime import timedelta
from typing import Any, cast

from imperalx.agents.base import Agent
from imperalx.data.base import DataProvider
from imperalx.data.schemas import MarketState, PortfolioState
from imperalx.errors import ImperalXError, InsufficientDataError, OptionChainError
from imperalx.events.detector import EventScan
from imperalx.logging import get_logger
from imperalx.options.chain import ChainAnalyzer
from imperalx.orchestration.state import TradingState
from imperalx.regime.classifier import build_classifier
from imperalx.volatility.engine import VolatilityEngine

log = get_logger("orchestration.nodes")

#: Keys every node may append to rather than replace.
ACCUMULATING = ("errors", "audit_log")


def merge(state: TradingState, update: dict[str, Any]) -> TradingState:
    """Merge one node's output into the state, respecting accumulating keys."""
    merged: TradingState = dict(state)  # type: ignore[assignment]
    for key, value in update.items():
        if key.startswith("_") or key in ACCUMULATING and isinstance(value, list):
            merged[key] = value  # type: ignore[literal-required]
        elif key == "narration" and isinstance(value, dict):
            merged[key] = {**merged.get("narration", {}), **value}  # type: ignore[literal-required]
        else:
            merged[key] = value  # type: ignore[literal-required]
    return merged


def agent_node(agent: Agent):  # type: ignore[no-untyped-def]
    """Wrap an agent as a graph node."""

    def node(state: TradingState) -> TradingState:
        try:
            update = agent.run(dict(state))
        except ImperalXError as exc:
            log.error("agent failed", agent=agent.name, error=str(exc))
            update = {"errors": [*state.get("errors", []), f"{agent.name}: {exc}"]}
        merged = merge(state, update)
        merged["audit_log"] = [*state.get("audit_log", []), *agent.audit.entries[-1:]]
        return merged

    node.__name__ = f"node_{agent.name}"
    return node


def build_market_state_node(config, provider: DataProvider):  # type: ignore[no-untyped-def]
    """Assemble the canonical :class:`MarketState`.

    This is the one node that is not a thin agent wrapper, because building the
    market state is where every data source is combined and where point-in-time
    correctness is enforced. It reuses exactly the engines the backtester uses.
    """
    volatility_engine = VolatilityEngine(config)
    classifier = build_classifier(config)
    analyzer = ChainAnalyzer(config)

    def node(state: TradingState) -> TradingState:
        symbol, asof = state["symbol"], state["asof"]
        errors = list(state.get("errors", []))
        scan = cast("EventScan | None", state.get("_scan"))

        try:
            start = asof.date() - timedelta(days=config.data.bar_lookback_days)
            bars = [b for b in provider.get_bars(symbol, start, asof.date()) if b.timestamp <= asof]
            if not bars:
                raise InsufficientDataError("no bars available", symbol=symbol)

            chain = provider.get_option_chain(symbol, asof)
            volatility = volatility_engine.analyze(symbol, asof, bars, chain)

            event = scan.primary if scan is not None else None
            event_regime = (
                scan.regime(asof, config.events.window_days_before, config.events.window_days_after)
                if scan is not None
                else None
            )
            from imperalx.data.schemas import EventRegime

            regime = classifier.classify(
                symbol, asof, bars, volatility, event_regime or EventRegime.NORMAL
            )
            view = analyzer.build_view(chain, asof, event)

            equity = float(state.get("equity", 100_000.0))
            portfolio = PortfolioState(
                asof=asof,
                equity=equity,
                cash=equity,
                peak_equity=equity,
                start_of_day_equity=equity,
            )
            sector = getattr(provider, "sector_for", lambda _s: "unknown")(symbol)

            market_state = MarketState(
                symbol=symbol,
                asof=asof,
                underlying_price=chain.underlying_price,
                regime=regime,
                volatility=volatility,
                event=event,
                chain=chain,
                bars=tuple(bars[-60:]),
                portfolio=portfolio,
                liquidity=view.liquidity,
                sector=sector,
                metadata={
                    "expiration": view.expiration.isoformat(),
                    "dte": view.dte,
                    "expiration_reason": view.selection_reason,
                },
            )
        except (ImperalXError, OptionChainError) as exc:
            log.warning("could not build market state", symbol=symbol, error=str(exc))
            return merge(
                state,
                {
                    "market_state": None,
                    "errors": [*errors, f"market_state: {exc}"],
                    "stage": "market_state",
                },
            )

        return merge(
            state, {"market_state": market_state, "errors": errors, "stage": "market_state"}
        )

    node.__name__ = "node_market_state"
    return node


__all__ = ["ACCUMULATING", "agent_node", "build_market_state_node", "merge"]
