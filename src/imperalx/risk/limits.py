"""Per-trade structural and quality limits.

These are the checks that do not depend on the portfolio at all — they ask
whether *this structure*, on its own terms, is one the system is allowed to
trade at any size.

Two groups:

**Structural** — properties of the trade's shape.  Defined risk, leg count,
DTE window, no naked short options, expiration on the correct side of a known
event.  These are near-absolute: a structure that fails one is not made
acceptable by a good score.

**Quality** — properties of the *analysis*.  Minimum score, minimum confidence,
positive expected edge, sane cost-to-max-profit.  These implement the risk
engine's independent re-check of what the scorer concluded.  The scorer already
applies these thresholds during selection; re-applying them here is deliberate
redundancy, because the scorer is the component most likely to be changed by
someone tuning for performance, and the risk gate must not depend on it having
been done correctly.
"""

from __future__ import annotations

from imperalx.config import RiskConfig
from imperalx.data.schemas import MarketState, OptionRight
from imperalx.risk.veto import RiskCheck
from imperalx.strategies.models import StrategyCandidate


def evaluate_structural(
    candidate: StrategyCandidate, market_state: MarketState, cfg: RiskConfig
) -> list[RiskCheck]:
    s = cfg.structural
    checks: list[RiskCheck] = []

    # ---- defined risk ----
    # `require_defined_risk` lives under `risk.quality` in configs/risk.yaml,
    # but it is a structural property of the trade, so it is checked here.
    if cfg.quality.require_defined_risk and not candidate.is_defined_risk:
        checks.append(
            RiskCheck.block(
                "defined_risk",
                "structure has unbounded loss; ImperalX does not trade undefined risk",
            )
        )
    else:
        checks.append(RiskCheck.ok("defined_risk", "loss is bounded by construction"))

    # ---- naked shorts ----
    naked = _naked_short_legs(candidate)
    if naked and not s.allow_naked_short_options:
        checks.append(
            RiskCheck.block(
                "naked_short_options",
                f"structure is net short options: {'; '.join(naked)}",
                observed=float(len(naked)),
                limit=0.0,
            )
        )
    else:
        checks.append(RiskCheck.ok("naked_short_options", "every short leg is protected"))

    # ---- leg count ----
    if candidate.leg_count > s.max_legs:
        checks.append(
            RiskCheck.block(
                "max_legs",
                f"{candidate.leg_count} legs exceeds the maximum {s.max_legs} "
                f"(Alpaca multi-leg orders support up to 4)",
                observed=float(candidate.leg_count),
                limit=float(s.max_legs),
            )
        )
    else:
        checks.append(
            RiskCheck.ok(
                "max_legs",
                f"{candidate.leg_count} legs",
                observed=float(candidate.leg_count),
                limit=float(s.max_legs),
            )
        )

    # ---- DTE window ----
    dte = candidate.days_to_expiration
    if dte < s.min_dte:
        checks.append(
            RiskCheck.block(
                "min_dte",
                f"{dte} days to expiration is below the minimum {s.min_dte}; "
                f"gamma and assignment risk are unmanageable this close",
                observed=float(dte),
                limit=float(s.min_dte),
            )
        )
    elif dte > s.max_dte:
        checks.append(
            RiskCheck.block(
                "max_dte",
                f"{dte} days to expiration exceeds the maximum {s.max_dte}",
                observed=float(dte),
                limit=float(s.max_dte),
            )
        )
    else:
        checks.append(
            RiskCheck.ok(
                "dte_window",
                f"{dte} days to expiration",
                observed=float(dte),
                limit=float(s.max_dte),
            )
        )

    # ---- expiration vs event ----
    if s.require_expiry_after_event and market_state.event is not None:
        event_date = market_state.event.event_timestamp.date()
        if candidate.expiration < event_date:
            checks.append(
                RiskCheck.block(
                    "expiry_before_event",
                    f"expiration {candidate.expiration} falls before the "
                    f"{market_state.event.event_type} event on {event_date}; "
                    f"the position would expire before the thesis resolves",
                )
            )
        else:
            checks.append(
                RiskCheck.ok("expiry_after_event", f"expiration covers the {event_date} event")
            )

    # ---- single-expiration structures only (execution constraint) ----
    expirations = {leg.expiration for leg in candidate.legs}
    if len(expirations) > 1:
        checks.append(
            RiskCheck.block(
                "multiple_expirations",
                f"structure spans {len(expirations)} expirations; the execution layer "
                f"submits single-expiration multi-leg orders only",
                observed=float(len(expirations)),
                limit=1.0,
            )
        )

    return checks


def evaluate_quality(candidate: StrategyCandidate, cfg: RiskConfig) -> list[RiskCheck]:
    q = cfg.quality
    checks: list[RiskCheck] = []

    if candidate.score < q.min_strategy_score:
        checks.append(
            RiskCheck.block(
                "min_strategy_score",
                f"strategy score {candidate.score:.3f} is below the risk minimum "
                f"{q.min_strategy_score:.3f}",
                observed=candidate.score,
                limit=q.min_strategy_score,
            )
        )
    else:
        checks.append(
            RiskCheck.ok(
                "min_strategy_score",
                f"score {candidate.score:.3f}",
                observed=candidate.score,
                limit=q.min_strategy_score,
            )
        )

    if candidate.confidence < q.min_confidence:
        checks.append(
            RiskCheck.block(
                "min_confidence",
                f"confidence {candidate.confidence:.3f} is below the risk minimum "
                f"{q.min_confidence:.3f}",
                observed=candidate.confidence,
                limit=q.min_confidence,
            )
        )
    else:
        checks.append(
            RiskCheck.ok(
                "min_confidence",
                f"confidence {candidate.confidence:.3f}",
                observed=candidate.confidence,
                limit=q.min_confidence,
            )
        )

    if candidate.expected_edge <= q.min_expected_edge:
        checks.append(
            RiskCheck.block(
                "expected_edge",
                f"model expected edge {candidate.expected_edge:+.4%} of notional does not "
                f"exceed the minimum {q.min_expected_edge:+.4%}",
                observed=candidate.expected_edge,
                limit=q.min_expected_edge,
            )
        )
    else:
        checks.append(
            RiskCheck.ok(
                "expected_edge",
                f"expected edge {candidate.expected_edge:+.4%}",
                observed=candidate.expected_edge,
                limit=q.min_expected_edge,
            )
        )

    # ---- cost vs reward ----
    # ``max_cost_to_max_profit`` is the literal ratio max_loss / max_profit.
    # At the default 0.80 this requires a reward-to-risk of at least 1.25:1 on
    # any capped-profit structure. Uncapped-profit structures skip the check —
    # there is no ratio to take — which is why a straddle is not exempted from
    # anything else in this file.
    if candidate.max_profit == float("inf"):
        checks.append(
            RiskCheck.ok("cost_to_max_profit", "profit is uncapped; ratio not applicable")
        )
    elif candidate.max_profit <= 0:
        checks.append(
            RiskCheck.block(
                "cost_to_max_profit",
                "structure has no positive maximum profit at any price",
                observed=candidate.max_profit,
                limit=0.0,
            )
        )
    else:
        ratio = candidate.max_loss / candidate.max_profit
        if ratio > q.max_cost_to_max_profit:
            checks.append(
                RiskCheck.block(
                    "cost_to_max_profit",
                    f"max loss is {ratio:.0%} of max profit, above the maximum "
                    f"{q.max_cost_to_max_profit:.0%} — too little reward for the risk",
                    observed=ratio,
                    limit=q.max_cost_to_max_profit,
                )
            )
        else:
            checks.append(
                RiskCheck.ok(
                    "cost_to_max_profit",
                    f"max loss is {ratio:.0%} of max profit",
                    observed=ratio,
                    limit=q.max_cost_to_max_profit,
                )
            )

    return checks


def _naked_short_legs(candidate: StrategyCandidate) -> list[str]:
    """Report any right on which the structure is *net short* options.

    The invariant that matters is quantity, not strike ordering.  A long option
    of the same right caps a short one's loss from *either* side — a long put
    above a short put is a bear put debit spread, a long put below it is a bull
    put credit spread, and both have bounded loss.  What is unbounded is being
    net short: two short puts against one long put leaves one uncovered,
    whatever the strikes.

    This deliberately mirrors the net-quantity test in
    :func:`~imperalx.strategies.models.analyze_payoff`, so the structural check
    and the payoff engine cannot disagree about what "defined risk" means.
    """
    naked: list[str] = []
    for right in (OptionRight.CALL, OptionRight.PUT):
        net = sum(leg.signed_quantity for leg in candidate.legs if leg.right is right)
        if net < 0:
            shorts = sorted(
                f"{leg.strike:g}{right.value[0].upper()}"
                for leg in candidate.legs
                if leg.right is right and not leg.is_long
            )
            naked.append(f"net short {abs(net)} {right.value}(s) [{', '.join(shorts)}]")
    return naked


__all__ = ["evaluate_quality", "evaluate_structural"]
