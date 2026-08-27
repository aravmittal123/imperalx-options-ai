"""Normalisation primitives for the scoring engine.

Scoring combines quantities in incompatible units — an expected edge in
fractions of notional, a liquidity score already in ``[0, 1]``, a win rate, a
reward-to-risk ratio.  Every one must land on a common ``[0, 1]`` scale before
a weighted sum means anything, and *how* that mapping is done materially changes
which strategy wins.

Two rules this module follows:

**Absolute, not relative.**  Normalising against the current candidate set
(min-max scaling) would guarantee that the best candidate always scores near 1.0
— even on a day when every candidate is terrible.  That directly undermines the
``NO_TRADE`` outcome, which is the whole point of Principle 4.  So the reference
scales here are *absolute* and configurable, and a bad day produces uniformly
low scores.

**Saturating, not linear.**  A 3:1 reward-to-risk is meaningfully better than
2:1; 12:1 versus 11:1 is noise, usually an artefact of a thin quote.  Saturating
curves stop extreme values from dominating a weighted sum.
"""

from __future__ import annotations

import math

#: Expected edge, as a fraction of notional, that maps to a score of ~0.75.
#: 0.5% of notional per trade is a strong result for a defined-risk options
#: structure; treating it as "very good but not maximal" leaves headroom.
EDGE_REFERENCE = 0.005

#: Reward-to-risk that maps to ~0.75.
REWARD_REFERENCE = 2.5


def clamp(value: float, lo: float = 0.0, hi: float = 1.0) -> float:
    return max(lo, min(hi, value))


#: No single scoring dimension may contribute a perfect 1.0. The exponential
#: curve below approaches 1.0 asymptotically but *reaches* it in float64 for
#: large inputs, so the ceiling is enforced explicitly rather than left to the
#: arithmetic. An outlier input should not be able to buy a perfect component.
SINGLE_DIMENSION_CEILING = 0.999


def saturating(value: float, reference: float, target: float = 0.75) -> float:
    """Map ``[0, inf)`` to ``[0, SINGLE_DIMENSION_CEILING]``, through ``(reference, target)``.

    Uses ``1 - exp(-k*x)`` with ``k`` solved so the curve hits ``target`` at
    ``reference``. Monotone and smooth, with an explicit ceiling below 1.0.
    """
    if reference <= 0:
        raise ValueError("reference must be positive")
    if value <= 0:
        return 0.0
    if not 0.0 < target < 1.0:
        raise ValueError("target must be in (0, 1)")
    k = -math.log(1.0 - target) / reference
    return clamp(1.0 - math.exp(-k * value), 0.0, SINGLE_DIMENSION_CEILING)


def signed_saturating(value: float, reference: float) -> float:
    """Like :func:`saturating` but maps negatives below 0.5.

    Used for expected edge, where the sign is the single most important fact:
    a negative expected edge must never score above the neutral midpoint,
    however attractive the structure looks on other dimensions.
    """
    if value >= 0:
        return 0.5 + 0.5 * saturating(value, reference)
    return 0.5 * (1.0 - saturating(abs(value), reference))


def edge_score(expected_edge: float, reference: float = EDGE_REFERENCE) -> float:
    """Expected edge (fraction of notional) -> ``[0, 1]``, 0.5 at zero edge."""
    return round(signed_saturating(expected_edge, reference), 4)


def reward_score(reward_to_risk: float, reference: float = REWARD_REFERENCE) -> float:
    """Reward-to-risk -> ``[0, 1]``. Infinite (uncapped) profit scores 0.9, not
    1.0 — uncapped upside is real but is not free, and a structure claiming it
    should not automatically beat everything with a defined target."""
    if reward_to_risk == float("inf"):
        return 0.90
    return round(saturating(max(0.0, reward_to_risk), reference), 4)


def cost_score(cost_ratio: float) -> float:
    """Friction as a fraction of gross premium -> ``[0, 1]``, higher is better.

    Steep by design: options edge is thin, and a structure giving up 25% of its
    premium to spreads and fees has usually given away the whole thesis.
    """
    return round(clamp(1.0 - clamp(cost_ratio) ** 0.65), 4)


def risk_efficiency(max_loss: float, notional: float, reward_to_risk: float) -> float:
    """How much of the account's risk budget the expected edge justifies.

    Blends reward-to-risk with the size of ``max_loss`` relative to notional, so
    a structure risking 8% of notional to earn the same edge as one risking 2%
    scores materially worse.
    """
    if notional <= 0:
        return 0.0
    loss_fraction = clamp(max_loss / notional, 0.0, 1.0)
    # 1.0 when risking nothing, ~0.5 at 5% of notional, ->0 well beyond.
    size_component = math.exp(-loss_fraction / 0.072)
    return round(clamp(0.55 * reward_score(reward_to_risk) + 0.45 * size_component), 4)


def confidence_from(
    regime_confidence: float,
    liquidity_score: float,
    historical_sample: int,
    data_completeness: float = 1.0,
    warnings: int = 0,
) -> float:
    """How much to trust this candidate's score, as distinct from how good it is.

    Deliberately separate from ``score``: a candidate can look excellent and be
    untrustworthy (thin history, degraded data, poor liquidity), and the risk
    engine gates on *both*.  Collapsing them into one number would hide exactly
    the case worth catching.
    """
    sample_component = clamp(math.log1p(max(0, historical_sample)) / math.log1p(60))
    penalty = 1.0 - clamp(0.06 * warnings, 0.0, 0.35)
    raw = (
        0.32 * clamp(regime_confidence)
        + 0.26 * clamp(liquidity_score)
        + 0.22 * sample_component
        + 0.20 * clamp(data_completeness)
    )
    return round(clamp(raw * penalty), 4)


def blend(components: dict[str, float], weights: dict[str, float]) -> float:
    """Weighted sum, renormalised over the components actually present.

    A missing component is *dropped and the remaining weights renormalised*,
    never defaulted to zero — treating "we could not measure liquidity" as
    "liquidity is terrible" would silently sink candidates over a data gap.
    """
    usable = {k: v for k, v in components.items() if v is not None and k in weights}
    if not usable:
        return 0.0
    total_weight = sum(weights[k] for k in usable)
    if total_weight <= 0:
        return 0.0
    return round(clamp(sum(usable[k] * weights[k] for k in usable) / total_weight), 4)


__all__ = [
    "EDGE_REFERENCE",
    "REWARD_REFERENCE",
    "SINGLE_DIMENSION_CEILING",
    "blend",
    "clamp",
    "confidence_from",
    "cost_score",
    "edge_score",
    "reward_score",
    "risk_efficiency",
    "saturating",
    "signed_saturating",
]
