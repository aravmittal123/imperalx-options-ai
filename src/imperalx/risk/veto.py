"""Risk decisions and the veto contract (spec §21).

The single most important invariant in ImperalX:

    **A rejected trade never reaches the execution layer.**

That is enforced structurally, not by convention:

* :class:`RiskDecision` is frozen. Nothing can flip ``approved`` after the fact.
* ``max_position_size`` is ``0`` on any rejection, so a caller that ignores
  ``approved`` and reads the size still cannot place a trade.
* :func:`assert_approved` is called at the top of every execution provider's
  ``submit_order``, and raises :class:`~imperalx.errors.RiskVetoError`.
* No LLM, agent, dashboard control or configuration flag can construct an
  approval — approvals come only from :class:`~imperalx.risk.engine.RiskEngine`,
  which is deterministic and has no LLM in it.

A :class:`RiskCheck` is one named rule's verdict.  Collecting all of them —
including the ones that passed — is what makes the audit log answer "why did
this trade get through?" and not only "why was it blocked?".
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import StrEnum
from typing import Any

from imperalx.errors import RiskVetoError


class Severity(StrEnum):
    """How a failed check affects the outcome."""

    BLOCK = "block"  # hard veto; the trade cannot proceed
    REDUCE = "reduce"  # allowed, but position size is cut
    WARN = "warn"  # recorded, does not change the outcome


@dataclass(frozen=True, slots=True)
class RiskCheck:
    """One rule's verdict."""

    name: str
    passed: bool
    severity: Severity = Severity.BLOCK
    message: str = ""
    observed: float | None = None
    limit: float | None = None
    size_multiplier: float = 1.0

    @property
    def blocks(self) -> bool:
        return not self.passed and self.severity is Severity.BLOCK

    @property
    def reduces(self) -> bool:
        return not self.passed and self.severity is Severity.REDUCE

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "passed": self.passed,
            "severity": str(self.severity),
            "message": self.message,
            "observed": None if self.observed is None else round(self.observed, 6),
            "limit": None if self.limit is None else round(self.limit, 6),
            "size_multiplier": self.size_multiplier,
        }

    @classmethod
    def ok(
        cls, name: str, message: str = "", observed: float | None = None, limit: float | None = None
    ) -> RiskCheck:
        return cls(name=name, passed=True, message=message, observed=observed, limit=limit)

    @classmethod
    def block(
        cls, name: str, message: str, observed: float | None = None, limit: float | None = None
    ) -> RiskCheck:
        return cls(
            name=name,
            passed=False,
            severity=Severity.BLOCK,
            message=message,
            observed=observed,
            limit=limit,
            size_multiplier=0.0,
        )

    @classmethod
    def reduce(
        cls,
        name: str,
        message: str,
        multiplier: float,
        observed: float | None = None,
        limit: float | None = None,
    ) -> RiskCheck:
        return cls(
            name=name,
            passed=False,
            severity=Severity.REDUCE,
            message=message,
            observed=observed,
            limit=limit,
            size_multiplier=max(0.0, multiplier),
        )

    @classmethod
    def warn(
        cls, name: str, message: str, observed: float | None = None, limit: float | None = None
    ) -> RiskCheck:
        return cls(
            name=name,
            passed=False,
            severity=Severity.WARN,
            message=message,
            observed=observed,
            limit=limit,
            size_multiplier=1.0,
        )


@dataclass(frozen=True)
class RiskDecision:
    """The risk engine's verdict on one candidate. Immutable by design."""

    approved: bool
    reasons: tuple[str, ...] = ()
    risk_score: float = 0.0
    max_position_size: int = 0
    checks: tuple[RiskCheck, ...] = ()
    sizing_detail: dict[str, Any] = field(default_factory=dict)
    candidate_id: str = ""
    strategy: str = ""
    symbol: str = ""

    def __post_init__(self) -> None:
        # Structural guarantee: a rejection can never carry a tradeable size.
        if not self.approved and self.max_position_size != 0:
            object.__setattr__(self, "max_position_size", 0)

    @property
    def blocking_checks(self) -> list[RiskCheck]:
        return [c for c in self.checks if c.blocks]

    @property
    def warnings(self) -> list[RiskCheck]:
        return [c for c in self.checks if not c.passed and c.severity is Severity.WARN]

    @property
    def reductions(self) -> list[RiskCheck]:
        return [c for c in self.checks if c.reduces]

    def to_audit(self) -> dict[str, Any]:
        return {
            "approved": self.approved,
            "candidate_id": self.candidate_id,
            "strategy": self.strategy,
            "symbol": self.symbol,
            "risk_score": round(self.risk_score, 4),
            "max_position_size": self.max_position_size,
            "reasons": list(self.reasons),
            "checks_run": len(self.checks),
            "checks_failed": [c.to_dict() for c in self.checks if not c.passed],
            "sizing": self.sizing_detail,
        }

    def explain(self) -> str:
        """Human-readable verdict for the CLI and dashboard."""
        if self.approved:
            head = (
                f"APPROVED — {self.strategy} on {self.symbol}, {self.max_position_size} contract(s)"
            )
            extra = [f"  reduced: {c.message}" for c in self.reductions]
            extra += [f"  warning: {c.message}" for c in self.warnings]
            return "\n".join([head, *extra])
        head = f"REJECTED — {self.strategy} on {self.symbol}"
        return "\n".join([head, *(f"  - {r}" for r in self.reasons)])

    @classmethod
    def rejected(
        cls, reasons: list[str], checks: list[RiskCheck] | None = None, **ids: Any
    ) -> RiskDecision:
        return cls(
            approved=False,
            reasons=tuple(reasons),
            risk_score=0.0,
            max_position_size=0,
            checks=tuple(checks or ()),
            **ids,
        )


def assert_approved(decision: RiskDecision | None, context: str = "execution") -> RiskDecision:
    """Gate every path into the execution layer.

    Called at the top of every :meth:`ExecutionProvider.submit_order`.  A missing
    decision is treated exactly like a rejection: there is no "no risk check was
    run" path to execution.
    """
    if decision is None:
        raise RiskVetoError(
            "no risk decision accompanies this order; execution requires an explicit approval",
            context=context,
        )
    if not decision.approved:
        raise RiskVetoError(
            "attempted to execute a trade the risk engine rejected",
            context=context,
            strategy=decision.strategy,
            symbol=decision.symbol,
            reasons=list(decision.reasons),
        )
    if decision.max_position_size <= 0:
        raise RiskVetoError(
            "risk decision approved but authorises zero contracts",
            context=context,
            strategy=decision.strategy,
        )
    return decision


__all__ = ["RiskCheck", "RiskDecision", "Severity", "assert_approved"]
