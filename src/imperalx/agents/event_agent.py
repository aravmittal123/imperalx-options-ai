"""Event Agent (spec §11).

Answers one question: *what is coming, when, and how much does it matter?*

Explicitly does **not** place trades, score strategies, or influence sizing. Its
output is an :class:`~imperalx.events.detector.EventScan`, whose ``importance``
scores are computed from proximity, confirmation status and the underlying's own
historical move distribution — never authored by a model. When an LLM is
configured it may add qualitative interpretation, which is carried alongside the
scan and read by nothing downstream except the dashboard.
"""

from __future__ import annotations

from typing import Any

from imperalx.agents.base import Agent
from imperalx.data.base import DataProvider
from imperalx.errors import ImperalXError
from imperalx.events.detector import CompositeEventDetector


class EventAgent(Agent):
    name = "event"
    writes = ("event_scan",)

    def __init__(self, config, provider: DataProvider, llm=None, audit=None) -> None:  # type: ignore[no-untyped-def]
        super().__init__(config, llm, audit)
        self.detector = CompositeEventDetector.from_config(config, provider)

    def run(self, state: dict[str, Any]) -> dict[str, Any]:
        symbol, asof = state["symbol"], state["asof"]
        horizon = self.config.events.window_days_before + 14

        try:
            scan = self.detector.scan(symbol, asof, horizon)
        except ImperalXError as exc:
            self.log.error("event scan failed", symbol=symbol, error=str(exc))
            return {"event_scan": None, "errors": [*state.get("errors", []), str(exc)]}

        payload = scan.to_dict()
        self.record(**payload)

        errors = list(state.get("errors", []))
        if not scan.is_complete:
            # A detector outage is not the same as calm markets, and must not be
            # allowed to look like it.
            errors.append(f"event scan incomplete: {scan.failures}")

        narration = dict(state.get("narration", {}))
        if scan.primary is not None:
            text = self.narrate("event_interpretation", payload)
            if text:
                narration["event"] = text

        return {
            "event_scan": payload,
            "_scan": scan,
            "errors": errors,
            "narration": narration,
            "stage": "events",
        }


__all__ = ["EventAgent"]
