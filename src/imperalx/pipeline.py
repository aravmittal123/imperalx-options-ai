"""The research pipeline — the deterministic core of ImperalX.

This is the loop the agent graph orchestrates and the backtester replays:

    events -> regime -> volatility -> chain -> candidates -> scoring
    -> selection (or NO_TRADE) -> RISK GATE -> approved trade (or veto)

Keeping it here, as plain synchronous code with no LLM and no broker, has three
consequences that matter:

* the backtester and the live paper loop execute **the same** decision logic, so
  research results and production behaviour cannot silently diverge;
* every stage is unit-testable without mocking an agent framework;
* the multi-agent layer becomes what it should be — orchestration around this
  loop — rather than the place the logic secretly lives.

Every stage writes an audit entry.  A completed run leaves behind a full record
of what was known, what was proposed, what was scored, and what the risk engine
did about it.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timedelta
from typing import Any

from imperalx.config import AppConfig
from imperalx.data.base import DataProvider
from imperalx.data.feature_store import FeatureStore
from imperalx.data.schemas import (
    MarketState,
    PortfolioState,
    RegimeState,
    VolatilityState,
)
from imperalx.errors import (
    DataError,
    ImperalXError,
    InsufficientDataError,
    OptionChainError,
    StrategyError,
)
from imperalx.events.detector import CompositeEventDetector, EventScan
from imperalx.logging import AuditLog, NullAuditLog, get_logger
from imperalx.options.chain import ChainAnalyzer, ChainView
from imperalx.regime.classifier import build_classifier
from imperalx.risk.engine import RiskDecision, RiskEngine
from imperalx.scoring.ranking import Decision, SelectionResult, StrategySelector
from imperalx.scoring.scorer import ScoreBreakdown, StrategyScorer
from imperalx.strategies.base import StrategyContext
from imperalx.strategies.models import StrategyCandidate
from imperalx.strategies.registry import StrategyRegistry, load_from_config

log = get_logger("pipeline")


@dataclass(slots=True)
class PipelineResult:
    """Everything one pipeline run produced."""

    symbol: str
    asof: datetime
    market_state: MarketState | None = None
    event_scan: EventScan | None = None
    candidates: list[StrategyCandidate] = field(default_factory=list)
    breakdowns: list[ScoreBreakdown] = field(default_factory=list)
    selection: SelectionResult | None = None
    risk_decision: RiskDecision | None = None
    approved: StrategyCandidate | None = None
    errors: list[str] = field(default_factory=list)
    stage_reached: str = "start"

    @property
    def is_tradeable(self) -> bool:
        return self.approved is not None and bool(
            self.risk_decision and self.risk_decision.approved
        )

    @property
    def outcome(self) -> str:
        """One word for the dashboard and the trade journal."""
        if self.errors and self.market_state is None:
            return "error"
        if self.selection is None:
            return "incomplete"
        if self.selection.decision is Decision.NO_TRADE:
            return "no_trade"
        if self.risk_decision is None:
            return "incomplete"
        return "approved" if self.risk_decision.approved else "vetoed"

    def summary(self) -> dict[str, Any]:
        return {
            "symbol": self.symbol,
            "asof": self.asof.isoformat(),
            "outcome": self.outcome,
            "stage_reached": self.stage_reached,
            "regime": self.market_state.regime.label if self.market_state else None,
            "candidates": len(self.candidates),
            "selected": self.selection.selected.strategy
            if (self.selection and self.selection.selected)
            else None,
            "score": self.selection.selected.score
            if (self.selection and self.selection.selected)
            else None,
            "risk_approved": self.risk_decision.approved if self.risk_decision else None,
            "risk_reasons": list(self.risk_decision.reasons) if self.risk_decision else [],
            "size": self.approved.contracts if self.approved else 0,
            "errors": self.errors,
        }


class ResearchPipeline:
    """Runs the deterministic decision loop for one symbol at one point in time."""

    def __init__(
        self,
        config: AppConfig,
        provider: DataProvider,
        *,
        registry: StrategyRegistry | None = None,
        feature_store: FeatureStore | None = None,
        audit: AuditLog | None = None,
    ) -> None:
        self.config = config
        self.provider = provider
        self.store = feature_store
        self.audit = audit or NullAuditLog()

        self.registry = registry or load_from_config(config)
        self.events = CompositeEventDetector.from_config(config, provider)
        self.classifier = build_classifier(config)
        self.chain_analyzer = ChainAnalyzer(config)
        self.scorer = StrategyScorer(config, feature_store)
        self.selector = StrategySelector(config)
        self.risk = RiskEngine(config)

        from imperalx.volatility.engine import VolatilityEngine

        self.volatility = VolatilityEngine(config)

    # ---- main entry ------------------------------------------------------

    def run(
        self,
        symbol: str,
        asof: datetime,
        portfolio: PortfolioState | None = None,
    ) -> PipelineResult:
        result = PipelineResult(symbol=symbol.upper(), asof=asof)
        self.audit.record("pipeline_start", symbol=symbol, asof=asof.isoformat())

        try:
            market_state, chain_view = self._build_market_state(symbol, asof, portfolio, result)
        except ImperalXError as exc:
            result.errors.append(str(exc))
            self.audit.record("pipeline_error", failed_stage=result.stage_reached, **exc.to_dict())
            log.warning(
                "pipeline halted", symbol=symbol, stage=result.stage_reached, error=str(exc)
            )
            return result

        result.market_state = market_state
        if self.store is not None:
            self.store.write_features(symbol, asof, market_state.summary(), self.audit.run_id)

        # ---- candidate generation ----
        result.stage_reached = "candidates"
        result.candidates = self._generate(market_state, chain_view, result)
        self.audit.record(
            "candidates_generated",
            symbol=symbol,
            count=len(result.candidates),
            by_strategy=_count_by(result.candidates),
        )

        # ---- scoring ----
        result.stage_reached = "scoring"
        scored, breakdowns = self.scorer.score_all(result.candidates, market_state)
        result.candidates = scored
        result.breakdowns = breakdowns
        self.audit.record(
            "candidates_scored",
            symbol=symbol,
            scores=[
                {"strategy": c.strategy, "score": c.score, "confidence": c.confidence}
                for c in scored[:8]
            ],
        )

        # ---- selection ----
        result.stage_reached = "selection"
        selection = self.selector.select(scored, market_state, breakdowns)
        result.selection = selection
        self.audit.record("selection", symbol=symbol, **selection.to_audit())
        if self.store is not None:
            self.store.record_decision(
                symbol,
                asof,
                str(selection.decision),
                selection.selected.strategy if selection.selected else None,
                selection.selected.score if selection.selected else None,
                list(selection.reasons),
                self.audit.run_id,
            )

        if not selection.is_trade or selection.selected is None:
            result.stage_reached = "no_trade"
            return result

        # ---- RISK GATE: independent, deterministic, holds veto authority ----
        result.stage_reached = "risk"
        decision = self.risk.evaluate(selection.selected, market_state)
        result.risk_decision = decision
        self.audit.record("risk_decision", **decision.to_audit())  # carries its own symbol

        if decision.approved:
            result.approved = selection.selected.with_size(decision.max_position_size)
            result.stage_reached = "approved"
            log.info(
                "trade approved by risk engine",
                symbol=symbol,
                strategy=result.approved.strategy,
                contracts=result.approved.contracts,
            )
        else:
            result.stage_reached = "vetoed"
            log.info("trade vetoed by risk engine", symbol=symbol, reasons=list(decision.reasons))

        return result

    # ---- stages ----------------------------------------------------------

    def _build_market_state(
        self,
        symbol: str,
        asof: datetime,
        portfolio: PortfolioState | None,
        result: PipelineResult,
    ) -> tuple[MarketState, ChainView]:
        cfg = self.config

        result.stage_reached = "events"
        scan = self.events.scan(symbol, asof, cfg.events.window_days_before + 14)
        result.event_scan = scan
        self.audit.record("event_scan", **scan.to_dict())
        if not scan.is_complete:
            result.errors.append(f"event scan incomplete: {scan.failures}")
        event = scan.primary
        event_regime = scan.regime(
            asof, cfg.events.window_days_before, cfg.events.window_days_after
        )

        result.stage_reached = "data"
        lookback_start = asof.date() - timedelta(days=cfg.data.bar_lookback_days)
        bars = self.provider.get_bars(symbol, lookback_start, asof.date())
        bars = [b for b in bars if b.timestamp <= asof]  # point-in-time guard
        if not bars:
            raise InsufficientDataError("no bars available", symbol=symbol, asof=asof.isoformat())

        spot = bars[-1].close

        result.stage_reached = "chain"
        try:
            chain = self.provider.get_option_chain(symbol, asof)
        except DataError as exc:
            raise OptionChainError(
                "option chain unavailable", symbol=symbol, asof=asof.isoformat(), cause=str(exc)
            ) from exc
        spot = chain.underlying_price or spot

        result.stage_reached = "volatility"
        volatility: VolatilityState = self.volatility.analyze(symbol, asof, bars, chain)

        result.stage_reached = "regime"
        regime: RegimeState = self.classifier.classify(symbol, asof, bars, volatility, event_regime)
        self.audit.record(
            "regime",
            symbol=symbol,
            label=regime.label,
            confidence=regime.confidence,
            rationale=list(regime.rationale),
        )

        result.stage_reached = "chain_view"
        chain_view = self.chain_analyzer.build_view(chain, asof, event)

        sector = getattr(self.provider, "sector_for", lambda _s: "unknown")(symbol)
        market_state = MarketState(
            symbol=symbol.upper(),
            asof=asof,
            underlying_price=spot,
            regime=regime,
            volatility=volatility,
            event=event,
            chain=chain,
            bars=tuple(bars[-60:]),
            portfolio=portfolio,
            liquidity=chain_view.liquidity,
            sector=sector,
            metadata={
                "expiration": chain_view.expiration.isoformat(),
                "dte": chain_view.dte,
                "expiration_reason": chain_view.selection_reason,
                "event_regime": str(event_regime),
            },
        )
        self.audit.record("market_state", **market_state.summary())
        return market_state, chain_view

    def _generate(
        self, market_state: MarketState, chain_view: ChainView, result: PipelineResult
    ) -> list[StrategyCandidate]:
        out: list[StrategyCandidate] = []
        for strategy in self.registry:
            spec = self.registry.spec(strategy.key)
            try:
                if not strategy.supports(market_state):
                    log.debug(
                        "strategy declined", strategy=strategy.key, symbol=market_state.symbol
                    )
                    continue
                context = StrategyContext(self.config, market_state, chain_view, spec)
                produced = strategy.generate_candidates(context)
            except StrategyError as exc:
                result.errors.append(f"{strategy.key}: {exc}")
                log.error("strategy failed", strategy=strategy.key, error=str(exc))
                self.audit.record("strategy_error", strategy=strategy.key, **exc.to_dict())
                continue
            except Exception as exc:  # noqa: BLE001 - one broken plugin must not kill the run
                result.errors.append(f"{strategy.key}: unexpected {type(exc).__name__}: {exc}")
                log.exception("strategy raised unexpectedly", strategy=strategy.key)
                self.audit.record("strategy_error", strategy=strategy.key, error=str(exc))
                continue
            out.extend(produced)

        cap = self.config.strategies_runtime.max_total_candidates
        if len(out) > cap:
            out.sort(key=lambda c: -c.expected_edge)
            out = out[:cap]
        return out


def _count_by(candidates: list[StrategyCandidate]) -> dict[str, int]:
    counts: dict[str, int] = {}
    for c in candidates:
        counts[c.strategy] = counts.get(c.strategy, 0) + 1
    return counts


__all__ = ["PipelineResult", "ResearchPipeline"]
