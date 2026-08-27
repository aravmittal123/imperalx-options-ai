"""Meta-strategy selection (spec §45) — and the ``NO_TRADE`` decision (§4).

The selector is independent of every individual strategy implementation.  It
sees only scored candidates and the market state, and it answers one question:
*which of these, if any, should go to the risk engine?*

``NO_TRADE`` is a first-class outcome, not an error path.  A system that always
finds something to trade is not selecting; it is rationalising.  The selector
returns ``NO_TRADE`` when:

* no strategy plugin produced a candidate at all;
* the best score is below ``scoring.min_strategy_score``;
* the best candidate's confidence is below ``scoring.min_confidence``;
* the model expected edge is not positive;
* the structure is not defined-risk;
* the top two candidates are statistically indistinguishable *and* neither
  clears the threshold comfortably — ambiguity is a reason to wait.

Every rejection carries its reason, and those reasons are written to the audit
log.  A day of ``NO_TRADE`` decisions with clear reasons is a working system,
and the demo (§51) shows exactly that case on purpose.

**The selector does not approve trades.**  It nominates one candidate.  The
deterministic risk engine independently decides whether it may execute, and can
veto anything the selector chose.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime
from enum import StrEnum

from imperalx.config import AppConfig
from imperalx.data.schemas import MarketState
from imperalx.logging import get_logger
from imperalx.scoring.scorer import ScoreBreakdown
from imperalx.strategies.models import StrategyCandidate

log = get_logger("scoring.ranking")


class Decision(StrEnum):
    SELECT = "select"
    NO_TRADE = "no_trade"


@dataclass(frozen=True, slots=True)
class SelectionResult:
    """What the selector concluded, and why."""

    decision: Decision
    selected: StrategyCandidate | None
    reasons: tuple[str, ...]
    ranked: tuple[StrategyCandidate, ...] = ()
    breakdowns: tuple[ScoreBreakdown, ...] = ()
    asof: datetime | None = None
    rejected: dict[str, str] = field(default_factory=dict)

    @property
    def is_trade(self) -> bool:
        return self.decision is Decision.SELECT and self.selected is not None

    @property
    def runner_up(self) -> StrategyCandidate | None:
        return self.ranked[1] if len(self.ranked) > 1 else None

    def to_audit(self) -> dict[str, object]:
        return {
            "decision": str(self.decision),
            "selected_strategy": self.selected.strategy if self.selected else None,
            "selected_candidate_id": self.selected.candidate_id if self.selected else None,
            "score": self.selected.score if self.selected else None,
            "confidence": self.selected.confidence if self.selected else None,
            "reasons": list(self.reasons),
            "candidates_considered": len(self.ranked),
            "candidate_summary": [
                {
                    "strategy": c.strategy,
                    "score": c.score,
                    "confidence": c.confidence,
                    "expected_edge": round(c.expected_edge, 5),
                    "max_loss": c.max_loss,
                    "liquidity": c.liquidity_score,
                }
                for c in self.ranked[:8]
            ],
            "rejected": self.rejected,
        }


class StrategySelector:
    """Chooses at most one candidate, or declines to trade."""

    #: Two candidates within this score gap are treated as indistinguishable.
    AMBIGUITY_BAND = 0.02
    #: How far above the minimum a score must sit to break an ambiguous tie.
    COMFORT_MARGIN = 0.05

    def __init__(self, config: AppConfig) -> None:
        self.config = config
        self.cfg = config.scoring

    def select(
        self,
        candidates: list[StrategyCandidate],
        market_state: MarketState,
        breakdowns: list[ScoreBreakdown] | None = None,
    ) -> SelectionResult:
        asof = market_state.asof
        rejected: dict[str, str] = {}

        if not candidates:
            return SelectionResult(
                decision=Decision.NO_TRADE,
                selected=None,
                asof=asof,
                reasons=("no strategy produced a candidate for this market state",),
            )

        ranked = sorted(candidates, key=lambda c: (-c.score, -c.confidence))
        best = ranked[0]

        # ---- hard gates, evaluated in order of how disqualifying they are ----
        gates: list[tuple[bool, str]] = [
            (
                not best.is_defined_risk,
                "best candidate is not defined-risk",
            ),
            (
                best.expected_edge <= self._min_edge(),
                f"model expected edge {best.expected_edge:+.4%} of notional is not positive",
            ),
            (
                best.score < self.cfg.min_strategy_score,
                f"best score {best.score:.3f} is below the minimum {self.cfg.min_strategy_score:.3f}",
            ),
            (
                best.confidence < self.cfg.min_confidence,
                f"confidence {best.confidence:.3f} is below the minimum {self.cfg.min_confidence:.3f}",
            ),
        ]

        failures = [reason for failed, reason in gates if failed]
        if failures:
            for candidate in ranked[:5]:
                rejected[candidate.candidate_id] = f"{candidate.strategy} @ {candidate.score:.3f}"
            log.info(
                "NO_TRADE",
                symbol=market_state.symbol,
                reasons=len(failures),
                best_score=round(best.score, 4),
                best_strategy=best.strategy,
            )
            return SelectionResult(
                decision=Decision.NO_TRADE,
                selected=None,
                asof=asof,
                reasons=tuple(failures),
                ranked=tuple(ranked),
                breakdowns=tuple(breakdowns or ()),
                rejected=rejected,
            )

        # ---- ambiguity check ----
        runner_up = ranked[1] if len(ranked) > 1 else None
        if runner_up is not None and (best.score - runner_up.score) < self.AMBIGUITY_BAND:
            comfortable = best.score >= self.cfg.min_strategy_score + self.COMFORT_MARGIN
            if not comfortable:
                reason = (
                    f"{best.strategy} ({best.score:.3f}) and {runner_up.strategy} "
                    f"({runner_up.score:.3f}) are indistinguishable and neither clears "
                    f"the threshold comfortably"
                )
                log.info("NO_TRADE (ambiguous)", symbol=market_state.symbol, reason=reason)
                return SelectionResult(
                    decision=Decision.NO_TRADE,
                    selected=None,
                    asof=asof,
                    reasons=(reason,),
                    ranked=tuple(ranked),
                    breakdowns=tuple(breakdowns or ()),
                )

        reasons = [
            f"{best.strategy} scored {best.score:.3f} (minimum {self.cfg.min_strategy_score:.2f})",
            f"confidence {best.confidence:.3f} (minimum {self.cfg.min_confidence:.2f})",
            f"model expected edge {best.expected_edge:+.3%} of notional",
            f"regime {market_state.regime.label}",
        ]
        if runner_up is not None:
            reasons.append(
                f"chosen over {runner_up.strategy} ({runner_up.score:.3f}) "
                f"by {best.score - runner_up.score:.3f}"
            )
        reasons.extend(best.rationale[:3])

        log.info(
            "strategy selected",
            symbol=market_state.symbol,
            strategy=best.strategy,
            score=round(best.score, 4),
            confidence=round(best.confidence, 4),
        )
        return SelectionResult(
            decision=Decision.SELECT,
            selected=best,
            asof=asof,
            reasons=tuple(reasons),
            ranked=tuple(ranked),
            breakdowns=tuple(breakdowns or ()),
        )

    def _min_edge(self) -> float:
        return float(self.config.risk.quality.min_expected_edge)

    # ---- research helpers ------------------------------------------------

    def compare(self, candidates: list[StrategyCandidate]) -> list[dict[str, object]]:
        """Side-by-side comparison table, used by ``imperalx strategy evaluate``."""
        rows: list[dict[str, object]] = []
        for c in sorted(candidates, key=lambda x: -x.score):
            rows.append(
                {
                    "strategy": c.strategy,
                    "score": round(c.score, 4),
                    "confidence": round(c.confidence, 4),
                    "expected_edge": round(c.expected_edge, 5),
                    "max_loss": round(c.max_loss, 2),
                    "max_profit": None if c.max_profit == float("inf") else round(c.max_profit, 2),
                    "reward_to_risk": None
                    if c.reward_to_risk == float("inf")
                    else c.reward_to_risk,
                    "required_move": round(c.required_move_pct, 4) if c.required_move_pct else None,
                    "liquidity": c.liquidity_score,
                    "regime_fit": c.regime_fit_score,
                    "historical": c.historical_score,
                    "history_n": c.historical_sample_size,
                    "defined_risk": c.is_defined_risk,
                    "legs": c.leg_count,
                    "dte": c.days_to_expiration,
                }
            )
        return rows


__all__ = ["Decision", "SelectionResult", "StrategySelector"]
