"""Execution Agent (spec §25).

Builds and submits the order — and only ever through
:meth:`ExecutionProvider.submit_order`, which verifies the risk approval before
delegating to the provider. The agent therefore *cannot* execute a vetoed trade
even if a bug elsewhere handed it one.

Defaults to a dry run. Submitting a paper order requires an explicit
``execute=True``, so the graph can be exercised end to end in tests and demos
with no possibility of reaching a broker.
"""

from __future__ import annotations

from typing import Any

from imperalx.agents.base import Agent
from imperalx.errors import ExecutionError, RiskVetoError
from imperalx.execution.base import ExecutionProvider
from imperalx.execution.order_builder import build_order, describe_order


class ExecutionAgent(Agent):
    name = "execution"
    writes = ("execution_result",)

    def __init__(  # type: ignore[no-untyped-def]
        self,
        config,
        provider: ExecutionProvider | None = None,
        execute: bool = False,
        llm=None,
        audit=None,
    ) -> None:
        super().__init__(config, llm, audit)
        self.provider = provider
        self.execute = execute

    def run(self, state: dict[str, Any]) -> dict[str, Any]:
        approved = state.get("approved")
        decision = state.get("risk_decision")
        if approved is None or decision is None or not decision.approved:
            return {"stage": "execution"}

        order = build_order(approved, decision, self.config)
        description = describe_order(order)

        if not self.execute or self.provider is None:
            result = {
                "submitted": False,
                "mode": "dry_run",
                "order": order.to_dict(),
                "description": description,
            }
            self.record(**result)
            self.log.info("dry run: order built but not submitted", order=description)
            return {"execution_result": result, "stage": "execution"}

        try:
            execution = self.provider.submit_order(order, decision)
        except (RiskVetoError, ExecutionError) as exc:
            result = {"submitted": False, "error": str(exc), "description": description}
            self.record(**result)
            self.log.error("order submission failed", error=str(exc))
            return {
                "execution_result": result,
                "errors": [*state.get("errors", []), str(exc)],
                "stage": "execution",
            }

        result = {"submitted": True, "description": description, **execution.to_audit()}
        self.record(**result)
        return {"execution_result": result, "stage": "execution"}


__all__ = ["ExecutionAgent"]
