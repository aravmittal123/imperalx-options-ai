"""Position sizing.

Size is derived from the **risk budget**, not from available capital:

    contracts = (equity * max_risk_per_trade) / max_loss_per_contract

That single line is what makes ``max_risk_per_trade`` mean what it says.  Sizing
by buying power instead — the common alternative — makes the position size a
function of how cheap the options happen to be, which is exactly backwards: the
cheapest options are cheap because they are least likely to pay off.

Then every other limit **caps** that number, and the smallest cap wins:

* notional cap (``max_notional_per_trade``)
* absolute cap (``max_contracts_per_trade``)
* portfolio exposure headroom
* open-interest cap (never take a position the contract's own market cannot absorb)
* drawdown ladder multiplier

Rounding is **down**, always.  A position that rounds up past a limit is a
position that violates the limit.

``kelly_fraction`` is available and capped hard at ``kelly_fraction_cap``.  Full
Kelly on an edge estimate this uncertain would be reckless — the estimate's own
error dominates the sizing — so the cap is not a suggestion.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

from imperalx.config import RiskConfig
from imperalx.data.schemas import PortfolioState
from imperalx.errors import CalculationError
from imperalx.strategies.models import StrategyCandidate


@dataclass(frozen=True, slots=True)
class SizingResult:
    contracts: int
    method: str
    risk_budget: float
    risk_per_contract: float
    caps_applied: dict[str, int] = field(default_factory=dict)
    binding_cap: str = ""
    notes: tuple[str, ...] = ()

    def to_dict(self) -> dict[str, object]:
        return {
            "contracts": self.contracts,
            "method": self.method,
            "risk_budget": round(self.risk_budget, 2),
            "risk_per_contract": round(self.risk_per_contract, 2),
            "caps_applied": self.caps_applied,
            "binding_cap": self.binding_cap,
            "notes": list(self.notes),
        }


def size_position(
    candidate: StrategyCandidate,
    portfolio: PortfolioState | None,
    cfg: RiskConfig,
    *,
    extra_caps: dict[str, int | None] | None = None,
    size_multiplier: float = 1.0,
) -> SizingResult:
    """Compute the authorised contract count."""
    notes: list[str] = []

    if candidate.max_loss <= 0:
        raise CalculationError(
            "cannot size a position with non-positive max loss",
            strategy=candidate.strategy,
            max_loss=candidate.max_loss,
        )

    if portfolio is None:
        return SizingResult(
            contracts=0,
            method=cfg.sizing.method,
            risk_budget=0.0,
            risk_per_contract=candidate.max_loss,
            binding_cap="no_portfolio_state",
            notes=("no portfolio state: cannot size against a risk budget",),
        )

    equity = portfolio.equity
    risk_per_contract = candidate.max_loss

    # ---- base size from the risk budget ----
    if cfg.sizing.method == "fixed_contracts":
        base = cfg.min_contracts
        budget = risk_per_contract * base
        notes.append(f"fixed sizing at {base} contract(s)")
    elif cfg.sizing.method == "kelly_fraction":
        fraction = min(cfg.sizing.kelly_fraction_cap, _kelly_fraction(candidate))
        budget = equity * fraction
        base = int(budget // risk_per_contract)
        notes.append(f"kelly fraction {fraction:.3f} (capped at {cfg.sizing.kelly_fraction_cap})")
    else:  # risk_budget
        budget = equity * cfg.max_risk_per_trade
        base = int(budget // risk_per_contract)
        notes.append(f"risk budget {budget:,.0f} / {risk_per_contract:,.0f} per contract")

    caps: dict[str, int] = {"risk_budget": base}

    # ---- notional cap ----
    gross_per_contract = abs(candidate.net_debit) if candidate.net_debit != 0 else risk_per_contract
    if gross_per_contract > 0:
        caps["notional"] = int((equity * cfg.max_notional_per_trade) // gross_per_contract)

    # ---- absolute cap ----
    caps["absolute"] = cfg.max_contracts_per_trade

    # ---- external caps (exposure headroom, open interest) ----
    for name, value in (extra_caps or {}).items():
        if value is not None:
            caps[name] = int(value)

    contracts = min(caps.values())

    # ---- drawdown multiplier, applied last ----
    if size_multiplier < 1.0:
        before = contracts
        contracts = int(math.floor(contracts * size_multiplier))
        notes.append(f"drawdown multiplier {size_multiplier:.2f} reduced {before} -> {contracts}")
        caps["drawdown_multiplier"] = contracts

    contracts = max(0, contracts)
    binding = min(caps, key=lambda k: caps[k]) if caps else ""

    if 0 < contracts < cfg.min_contracts:
        notes.append(
            f"computed size {contracts} is below the minimum {cfg.min_contracts}; "
            f"the trade is too large for the risk budget"
        )
        contracts = 0

    return SizingResult(
        contracts=contracts,
        method=cfg.sizing.method,
        risk_budget=budget,
        risk_per_contract=risk_per_contract,
        caps_applied=caps,
        binding_cap=binding,
        notes=tuple(notes),
    )


def _kelly_fraction(candidate: StrategyCandidate) -> float:
    """Kelly fraction from the candidate's model probability and payoff ratio.

    ``f* = p - (1-p)/b``.  Returns 0 for any non-positive result — Kelly saying
    "bet nothing" is a real answer and must not be floored to a small positive.
    """
    p = float(candidate.metadata.get("probability_of_profit", 0.0))
    b = candidate.reward_to_risk
    if b == float("inf") or b <= 0 or not 0 < p < 1:
        return 0.0
    f = p - (1.0 - p) / b
    return max(0.0, f)


def risk_per_trade_pct(contracts: int, candidate: StrategyCandidate, equity: float) -> float:
    """Fraction of equity at risk at this size — used to verify the sizing held."""
    if equity <= 0:
        return 1.0
    return (candidate.max_loss * contracts) / equity


__all__ = ["SizingResult", "risk_per_trade_pct", "size_position"]
