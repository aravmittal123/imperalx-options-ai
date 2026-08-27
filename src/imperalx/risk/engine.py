"""The deterministic risk engine (spec §20) — the component with veto authority.

Everything upstream of this file *proposes*.  This file *decides*.  Three
properties make that decision trustworthy, and all three are structural rather
than procedural:

**It is deterministic.**  No LLM, no randomness, no network call, no I/O.  The
same candidate and the same portfolio state always produce the same verdict,
which means a rejection can be reproduced and argued with, and an approval can
be replayed in a test.

**It re-derives what it gates on.**  The scorer already applies score and
confidence thresholds; the strategy plugin already claims defined risk; the
options analyzer already measured liquidity.  This engine checks all of them
again from the candidate's own legs.  That redundancy is the point: the scorer
and the plugins are the components most likely to be modified by someone tuning
for performance, and the gate must not inherit their bugs.

**Failure is rejection.**  If the engine itself raises — bad input, a
calculation error, an unexpected state — the result is a rejection with the
error recorded, never an approval and never an exception propagating to a
caller who might treat it as "no objection".

Ordering: the cheapest, most disqualifying checks run first, but **every** check
runs regardless, because a trade blocked for four reasons is a more useful audit
record than one blocked for the first reason found.
"""

from __future__ import annotations

from typing import Any

from imperalx.config import AppConfig
from imperalx.data.schemas import MarketState, PortfolioState
from imperalx.errors import CalculationError, ImperalXError
from imperalx.logging import get_logger
from imperalx.risk import drawdown, exposure, limits
from imperalx.risk import liquidity as risk_liquidity
from imperalx.risk.sizing import SizingResult, size_position
from imperalx.risk.veto import RiskCheck, RiskDecision
from imperalx.strategies.models import StrategyCandidate

log = get_logger("risk.engine")


class RiskEngine:
    """Evaluates a candidate against every configured limit."""

    def __init__(self, config: AppConfig) -> None:
        self.config = config
        self.cfg = config.risk

    # ---- main entry ------------------------------------------------------

    def evaluate(
        self,
        candidate: StrategyCandidate,
        market_state: MarketState,
        portfolio: PortfolioState | None = None,
    ) -> RiskDecision:
        """Approve or reject. Never raises — a failure to evaluate is a rejection."""
        ids: dict[str, Any] = {
            "candidate_id": candidate.candidate_id,
            "strategy": candidate.strategy,
            "symbol": candidate.symbol,
        }
        book = portfolio if portfolio is not None else market_state.portfolio

        try:
            return self._evaluate(candidate, market_state, book, ids)
        except ImperalXError as exc:
            log.error("risk evaluation failed; rejecting", error=str(exc), **ids)
            return RiskDecision.rejected(
                [f"risk engine could not evaluate this candidate: {exc.message}"],
                [RiskCheck.block("risk_engine_error", exc.message)],
                **ids,
            )
        except Exception as exc:  # noqa: BLE001 - a failed gate must fail closed
            log.exception("unexpected error in risk evaluation; rejecting", **ids)
            return RiskDecision.rejected(
                [f"risk engine raised {type(exc).__name__}; rejecting by default"],
                [RiskCheck.block("risk_engine_error", str(exc))],
                **ids,
            )

    # ---- implementation --------------------------------------------------

    def _evaluate(
        self,
        candidate: StrategyCandidate,
        market_state: MarketState,
        portfolio: PortfolioState | None,
        ids: dict[str, Any],
    ) -> RiskDecision:
        checks: list[RiskCheck] = []

        # 1. Structure — is this the shape of trade we permit at all?
        checks.extend(limits.evaluate_structural(candidate, market_state, self.cfg))

        # 2. Quality — is the analysis behind it strong enough?
        checks.extend(limits.evaluate_quality(candidate, self.cfg))

        # 3. Liquidity — can we get in and, more importantly, out?
        checks.extend(risk_liquidity.evaluate(candidate, market_state, self.cfg))

        # 4. Drawdown — should we be trading at all right now?
        checks.extend(drawdown.evaluate(portfolio, self.cfg))

        # 5. Exposure — does the portfolio have room for this?
        checks.extend(
            exposure.evaluate(candidate, market_state, portfolio, self.cfg, proposed_contracts=1)
        )

        blocking = [c for c in checks if c.blocks]
        if blocking:
            reasons = [c.message for c in blocking]
            log.info("risk VETO", reasons=len(reasons), first=reasons[0], **ids)
            return RiskDecision(
                approved=False,
                reasons=tuple(reasons),
                risk_score=0.0,
                max_position_size=0,
                checks=tuple(checks),
                **ids,
            )

        # 6. Sizing — every limit above passed, so how large may it be?
        sizing = self._size(candidate, market_state, portfolio, checks)

        if sizing.contracts < self.cfg.min_contracts:
            reason = (
                f"authorised size {sizing.contracts} is below the minimum "
                f"{self.cfg.min_contracts} (binding constraint: {sizing.binding_cap})"
            )
            checks.append(
                RiskCheck.block(
                    "position_size",
                    reason,
                    observed=float(sizing.contracts),
                    limit=float(self.cfg.min_contracts),
                )
            )
            log.info("risk VETO (size)", reason=reason, **ids)
            return RiskDecision(
                approved=False,
                reasons=(reason,),
                risk_score=0.0,
                max_position_size=0,
                checks=tuple(checks),
                sizing_detail=sizing.to_dict(),
                **ids,
            )

        # 7. Re-verify exposure at the *authorised* size, not at one contract.
        final_exposure = exposure.evaluate(
            candidate, market_state, portfolio, self.cfg, proposed_contracts=sizing.contracts
        )
        blocking_final = [c for c in final_exposure if c.blocks]
        checks.extend(c for c in final_exposure if not c.passed)
        if blocking_final:
            reasons = [f"at the authorised size: {c.message}" for c in blocking_final]
            log.info("risk VETO (exposure at size)", contracts=sizing.contracts, **ids)
            return RiskDecision(
                approved=False,
                reasons=tuple(reasons),
                risk_score=0.0,
                max_position_size=0,
                checks=tuple(checks),
                sizing_detail=sizing.to_dict(),
                **ids,
            )

        risk_score = self._risk_score(candidate, checks, sizing, portfolio)
        reductions = [c for c in checks if c.reduces]
        warnings = [c for c in checks if not c.passed and not c.blocks and not c.reduces]

        reasons = [
            f"approved for {sizing.contracts} contract(s)",
            f"risk at this size: {candidate.max_loss * sizing.contracts:,.0f} "
            f"({_pct(candidate.max_loss * sizing.contracts, portfolio)})",
            f"binding constraint: {sizing.binding_cap}",
            f"{sum(1 for c in checks if c.passed)}/{len(checks)} checks passed",
        ]
        reasons.extend(f"reduced: {c.message}" for c in reductions)
        reasons.extend(f"warning: {c.message}" for c in warnings)

        log.info(
            "risk APPROVED",
            contracts=sizing.contracts,
            risk_score=round(risk_score, 3),
            warnings=len(warnings),
            **ids,
        )
        return RiskDecision(
            approved=True,
            reasons=tuple(reasons),
            risk_score=risk_score,
            max_position_size=sizing.contracts,
            checks=tuple(checks),
            sizing_detail=sizing.to_dict(),
            **ids,
        )

    # ---- sizing ----------------------------------------------------------

    def _size(
        self,
        candidate: StrategyCandidate,
        market_state: MarketState,
        portfolio: PortfolioState | None,
        checks: list[RiskCheck],
    ) -> SizingResult:
        extra_caps: dict[str, int | None] = {
            "exposure_headroom": exposure.max_contracts_by_exposure(candidate, portfolio, self.cfg),
            "open_interest": risk_liquidity.max_contracts_by_open_interest(
                candidate, market_state, self.cfg
            ),
        }
        multiplier = drawdown.size_multiplier(portfolio, self.cfg)
        try:
            return size_position(
                candidate,
                portfolio,
                self.cfg,
                extra_caps=extra_caps,
                size_multiplier=multiplier,
            )
        except CalculationError as exc:
            checks.append(RiskCheck.block("sizing_error", exc.message))
            return SizingResult(
                contracts=0,
                method=self.cfg.sizing.method,
                risk_budget=0.0,
                risk_per_contract=candidate.max_loss,
                binding_cap="sizing_error",
                notes=(exc.message,),
            )

    # ---- reporting -------------------------------------------------------

    def _risk_score(
        self,
        candidate: StrategyCandidate,
        checks: list[RiskCheck],
        sizing: SizingResult,
        portfolio: PortfolioState | None,
    ) -> float:
        """0..1 — how comfortable the engine is with an approved trade.

        Not a gate (the gate already passed) but a useful signal for the
        dashboard and for post-hoc analysis of which approvals were marginal.
        """
        total = len(checks) or 1
        pass_rate = sum(1 for c in checks if c.passed) / total

        headroom_component = 1.0
        if portfolio is not None and portfolio.equity > 0:
            used = (candidate.max_loss * sizing.contracts) / (
                self.cfg.max_risk_per_trade * portfolio.equity
            )
            headroom_component = max(0.0, 1.0 - min(1.0, used))

        return round(
            0.45 * pass_rate
            + 0.25 * candidate.confidence
            + 0.20 * candidate.liquidity_score
            + 0.10 * headroom_component,
            4,
        )

    # ---- diagnostics -----------------------------------------------------

    def describe_limits(self) -> dict[str, Any]:
        """Full limit table for ``imperalx risk check`` — every number in force."""
        c = self.cfg
        return {
            "per_trade": {
                "max_risk_per_trade": c.max_risk_per_trade,
                "max_notional_per_trade": c.max_notional_per_trade,
                "min_contracts": c.min_contracts,
                "max_contracts_per_trade": c.max_contracts_per_trade,
            },
            "portfolio": {
                "max_portfolio_exposure": c.max_portfolio_exposure,
                "max_open_positions": c.max_open_positions,
                "max_positions_per_symbol": c.max_positions_per_symbol,
                "max_positions_per_strategy": c.max_positions_per_strategy,
                "max_positions_per_event": c.max_positions_per_event,
                "max_positions_per_sector": c.max_positions_per_sector,
                "max_correlated_exposure": c.max_correlated_exposure,
            },
            "drawdown": {
                "max_drawdown": c.max_drawdown,
                "daily_loss_limit": c.daily_loss_limit,
                "ladder": [
                    {
                        "threshold": r.threshold,
                        "size_multiplier": r.size_multiplier,
                        "label": r.label,
                    }
                    for r in c.drawdown_ladder
                ],
            },
            "liquidity": c.liquidity.model_dump(),
            "quality": c.quality.model_dump(),
            "structural": c.structural.model_dump(),
            "sizing": c.sizing.model_dump(),
        }

    def portfolio_status(self, portfolio: PortfolioState | None) -> dict[str, Any]:
        return {
            "drawdown": drawdown.status(portfolio, self.cfg),
            "exposure_headroom": round(exposure.headroom(portfolio, self.cfg), 2),
            "can_trade": drawdown.size_multiplier(portfolio, self.cfg) > 0,
        }


def _pct(amount: float, portfolio: PortfolioState | None) -> str:
    if portfolio is None or portfolio.equity <= 0:
        return "equity unknown"
    return f"{amount / portfolio.equity:.2%} of equity"


__all__ = ["RiskDecision", "RiskEngine"]
