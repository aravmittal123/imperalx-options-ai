"""Post-trade evaluation and *recommendations only* (spec §47).

This module can conclude that a strategy is underperforming in a regime. It
cannot act on that conclusion. There is no code path from here to a config
write, a threshold change, or a strategy being disabled — recommendations are
returned as text for a human to review, and the pull-request checklist in
``CONTRIBUTING.md`` is where they become changes.

That constraint is deliberate and worth defending: an agent that rewrites its
own risk rules in response to recent losses is not learning, it is drifting, and
the drift is invisible because the thing that would have caught it is the thing
that changed. Reproducibility requires that the rules at time T are knowable
from the repository at time T.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from imperalx.data.feature_store import FeatureStore
from imperalx.feedback.statistics import MIN_SAMPLE_FOR_CLAIM, score_calibration
from imperalx.feedback.trade_journal import JournalEntry
from imperalx.logging import get_logger

log = get_logger("feedback.evaluator")


@dataclass(frozen=True, slots=True)
class Recommendation:
    """A suggested change. Advisory only — never applied automatically."""

    subject: str  # strategy key, config path, or "system"
    finding: str
    suggestion: str
    evidence: dict[str, Any]
    confidence: str  # "low" | "moderate" | "high"

    def to_dict(self) -> dict[str, Any]:
        return {
            "subject": self.subject,
            "finding": self.finding,
            "suggestion": self.suggestion,
            "evidence": self.evidence,
            "confidence": self.confidence,
            "status": "ADVISORY — requires human review and a pull request",
        }


class PerformanceEvaluator:
    """Turns journal statistics into reviewable recommendations."""

    def __init__(self, store: FeatureStore) -> None:
        self.store = store

    def evaluate(
        self, strategies: list[str], entries: list[JournalEntry] | None = None
    ) -> list[Recommendation]:
        out: list[Recommendation] = []
        entries = entries or []

        for strategy in strategies:
            out.extend(self._evaluate_strategy(strategy))

        calibration = score_calibration(entries)
        if calibration.get("actionable") and not calibration.get("monotone"):
            out.append(
                Recommendation(
                    subject="scoring",
                    finding="Strategy score did not order trade outcomes.",
                    suggestion=(
                        "Review scoring weights in configs/default.yaml, and check whether "
                        "`min_strategy_score` is filtering on a signal that carries information. "
                        "Do not raise the threshold to improve results — that is fitting to noise."
                    ),
                    evidence=calibration,
                    confidence="moderate" if calibration["sample"] >= 40 else "low",
                )
            )

        log.info("evaluation complete", recommendations=len(out))
        return out

    def _evaluate_strategy(self, strategy: str) -> list[Recommendation]:
        out: list[Recommendation] = []
        overall = self.store.strategy_stats(strategy)
        n = int(overall["trades"])

        if n < MIN_SAMPLE_FOR_CLAIM:
            return out

        if float(overall["profit_factor"]) < 0.9 and n >= MIN_SAMPLE_FOR_CLAIM * 2:
            out.append(
                Recommendation(
                    subject=strategy,
                    finding=(
                        f"{strategy} has a profit factor of {overall['profit_factor']:.2f} "
                        f"over {n} trades."
                    ),
                    suggestion=(
                        "Investigate before disabling. Check whether the losses concentrate in "
                        "one regime — if so, tighten the regime filter in configs/strategies.yaml "
                        "rather than removing the strategy."
                    ),
                    evidence=dict(overall),
                    confidence="moderate" if n < 40 else "high",
                )
            )

        for row in self.store.regime_breakdown(strategy):
            trades = int(row.get("n") or 0)
            if trades < MIN_SAMPLE_FOR_CLAIM:
                continue
            win_rate = float(row.get("win_rate") or 0.0)
            total_pnl = float(row.get("total_pnl") or 0.0)
            if win_rate < 0.30 and total_pnl < 0:
                out.append(
                    Recommendation(
                        subject=strategy,
                        finding=(
                            f"{strategy} won {win_rate:.0%} of {trades} trades in regime "
                            f"`{row.get('regime_label')}`, losing {abs(total_pnl):,.0f} in total."
                        ),
                        suggestion=(
                            f"Consider excluding this regime from `{strategy}` in "
                            f"configs/strategies.yaml. Verify on out-of-sample data first — "
                            f"regime-specific findings overfit easily."
                        ),
                        evidence=dict(row),
                        confidence="moderate",
                    )
                )
        return out

    def render(self, recommendations: list[Recommendation]) -> str:
        if not recommendations:
            return "No recommendations: no finding met the minimum sample size."
        lines = [
            f"{len(recommendations)} advisory recommendation(s).",
            "None of these have been applied. Each requires human review and a PR.",
            "",
        ]
        for i, rec in enumerate(recommendations, 1):
            lines += [
                f"{i}. [{rec.subject}] ({rec.confidence} confidence)",
                f"   Finding:    {rec.finding}",
                f"   Suggestion: {rec.suggestion}",
                "",
            ]
        return "\n".join(lines)


__all__ = ["PerformanceEvaluator", "Recommendation"]
