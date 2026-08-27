"""Turning an approved candidate into a submittable order (spec §30).

Alpaca represents complex options orders with ``order_class="mleg"`` and
supports up to four legs.  This module is the single place a candidate becomes
that representation, which means the API, MCP and CLI providers all submit
*identical* orders — a divergence between execution paths would be very hard to
detect and very easy to introduce.

Two details that matter more than they look:

**Leg ratios, not absolute quantities.**  A multi-leg order carries a ratio per
leg and one order-level quantity.  A 2-contract iron condor is quantity 2 with
ratios 1/1/1/1, not four legs of quantity 2.  Getting this wrong silently
doubles the position.

**Deterministic client order ids.**  The id is derived from the candidate id and
the intended size, so if a submission times out and is retried, the broker sees
the same id and rejects the duplicate rather than opening a second position.
That is the difference between a network blip and an unintended 2x position.
"""

from __future__ import annotations

import hashlib
from math import gcd
from typing import Any

from imperalx.config import AppConfig
from imperalx.data.schemas import OrderSide
from imperalx.errors import ExecutionError
from imperalx.execution.base import OrderRequest
from imperalx.options.quotes import round_to_tick
from imperalx.risk.veto import RiskDecision
from imperalx.strategies.models import OptionLeg, StrategyCandidate


def build_order(
    candidate: StrategyCandidate,
    decision: RiskDecision,
    config: AppConfig,
    *,
    closing: bool = False,
) -> OrderRequest:
    """Build the multi-leg order for an approved candidate."""
    if not decision.approved:
        raise ExecutionError(
            "cannot build an order from a rejected risk decision",
            strategy=candidate.strategy,
            reasons=list(decision.reasons),
        )

    quantity = min(candidate.contracts, decision.max_position_size)
    if quantity <= 0:
        raise ExecutionError("risk decision authorises zero contracts", strategy=candidate.strategy)

    exec_cfg = config.execution
    legs = _normalise_ratios(list(candidate.legs))

    if len(legs) > exec_cfg.max_legs:
        raise ExecutionError(
            "structure exceeds the broker's multi-leg limit",
            legs=len(legs),
            max_legs=exec_cfg.max_legs,
        )
    if len({leg.expiration for leg in legs}) > 1:
        raise ExecutionError("multi-expiration structures are not supported by this order builder")

    limit_price = None
    if exec_cfg.order_type == "limit":
        limit_price = _net_limit_price(legs, config)

    return OrderRequest(
        symbol=candidate.symbol,
        legs=tuple(legs),
        quantity=quantity,
        order_type=exec_cfg.order_type,
        limit_price=limit_price,
        time_in_force=exec_cfg.time_in_force,
        client_order_id=deterministic_client_order_id(candidate, quantity, closing=closing),
        order_class="mleg" if len(legs) > 1 else "simple",
        strategy=candidate.strategy,
        candidate_id=candidate.candidate_id,
    )


def _normalise_ratios(legs: list[OptionLeg]) -> list[OptionLeg]:
    """Reduce leg quantities to their smallest integer ratio.

    Legs of 2/2/2/2 become 1/1/1/1 so the order-level quantity carries the size.
    """
    quantities = [leg.quantity for leg in legs]
    if not quantities:
        raise ExecutionError("cannot build an order with no legs")
    divisor = quantities[0]
    for q in quantities[1:]:
        divisor = gcd(divisor, q)
    if divisor <= 1:
        return legs
    return [leg.model_copy(update={"quantity": leg.quantity // divisor}) for leg in legs]


def _net_limit_price(legs: list[OptionLeg], config: AppConfig) -> float:
    """Net limit price for the structure, per share.

    Alpaca prices a multi-leg order as a single net debit (positive) or credit
    (negative).  The rule from ``execution.limit_price_rule`` is applied to the
    *net* mid, not per leg — applying it per leg would compound the edge across
    four legs and produce a limit nobody will fill.
    """
    exec_cfg = config.execution
    tick = config.costs.tick_size

    net_mid = sum(
        (1.0 if leg.side is OrderSide.BUY else -1.0) * leg.mid_price * leg.quantity for leg in legs
    )

    if exec_cfg.limit_price_rule == "mid":
        return round_to_tick(net_mid, tick)

    offset = exec_cfg.limit_edge_ticks * tick
    if exec_cfg.limit_price_rule == "mid_plus_edge":
        # Pay a little more for a debit, accept a little less for a credit.
        adjusted = net_mid + offset if net_mid >= 0 else net_mid + offset
        return round_to_tick(adjusted, tick)

    if exec_cfg.limit_price_rule == "marketable":
        # Cross fully: use the entry prices, which are already estimated fills.
        net_fill = sum(
            (1.0 if leg.side is OrderSide.BUY else -1.0) * leg.entry_price * leg.quantity
            for leg in legs
        )
        return round_to_tick(net_fill, tick)

    raise ExecutionError("unknown limit price rule", rule=exec_cfg.limit_price_rule)


def build_closing_order(position: Any, config: AppConfig) -> OrderRequest:
    """Build the order that closes an open position.

    Every leg reverses: a long leg is sold, a short leg is bought back, and the
    position intents become ``*_TO_CLOSE``. Two consequences worth being explicit
    about:

    * The net price flips sign. A structure opened for a debit closes for a
      credit, so ``limit_price`` on a closing order is negative where the opening
      order's was positive. Getting this wrong produces a limit nothing fills at.
    * The size is the position's own. A closing order cannot be larger than what
      is open, because it is derived from the position rather than proposed.
    """
    legs = _normalise_ratios(position.closing_legs())
    exec_cfg = config.execution
    tick = config.costs.tick_size

    limit_price = None
    if exec_cfg.order_type == "limit":
        net_mid = sum(
            (1.0 if leg.side is OrderSide.BUY else -1.0) * leg.mid_price * leg.quantity
            for leg in legs
        )
        if exec_cfg.limit_price_rule == "mid":
            limit_price = round_to_tick(net_mid, tick)
        else:
            # Exiting, we concede a little rather than paying up: accept slightly
            # less credit (or pay slightly more debit) to get filled.
            offset = exec_cfg.limit_edge_ticks * tick
            limit_price = round_to_tick(net_mid + offset, tick)

    return OrderRequest(
        symbol=position.symbol,
        legs=tuple(legs),
        quantity=position.contracts,
        order_type=exec_cfg.order_type,
        limit_price=limit_price,
        time_in_force=exec_cfg.time_in_force,
        client_order_id=closing_client_order_id(position),
        order_class="mleg" if len(legs) > 1 else "simple",
        strategy=position.strategy,
        candidate_id=position.candidate_id,
    )


def closing_client_order_id(position: Any) -> str:
    """Stable id for closing this specific position, so a retry is idempotent."""
    payload = "|".join(
        [
            position.position_id,
            position.symbol,
            position.strategy,
            str(position.contracts),
            "close",
        ]
    )
    return f"ipx-{hashlib.sha256(payload.encode()).hexdigest()[:20]}"


def deterministic_client_order_id(
    candidate: StrategyCandidate, quantity: int, *, closing: bool = False
) -> str:
    """A stable id for this exact intent.

    Same candidate + same size + same direction => same id, so a retry after a
    timeout is idempotent at the broker.
    """
    payload = "|".join(
        [
            candidate.candidate_id,
            candidate.symbol,
            candidate.strategy,
            candidate.expiration.isoformat(),
            str(quantity),
            "close" if closing else "open",
            *sorted(f"{leg.symbol}:{leg.side}:{leg.quantity}" for leg in candidate.legs),
        ]
    )
    digest = hashlib.sha256(payload.encode()).hexdigest()[:20]
    return f"ipx-{digest}"


def describe_order(request: OrderRequest) -> str:
    """One-line human-readable order description for confirmation prompts."""
    legs = ", ".join(
        f"{'BUY' if leg.side is OrderSide.BUY else 'SELL'} {leg.quantity}x "
        f"{leg.strike:g}{leg.right.value[0].upper()}"
        for leg in request.legs
    )
    price = "market" if request.limit_price is None else f"net {request.limit_price:+.2f}"
    return (
        f"{request.strategy} on {request.symbol}: {request.quantity}x [{legs}] "
        f"exp {request.legs[0].expiration} @ {price} ({request.time_in_force})"
    )


__all__ = ["build_order", "describe_order", "deterministic_client_order_id"]
