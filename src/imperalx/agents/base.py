"""The agent contract.

Spec §22 is explicit: *do not create agents just for presentation.* Each agent
here owns one stage of the deterministic pipeline and adds exactly one thing on
top of it — orchestration, and (where it helps) narration.

The division that makes this honest: **an agent never computes anything the
pipeline does not already compute.** It calls into the same engines the
backtester uses, so a decision reached through the agent graph and the same
decision reached through :class:`~imperalx.pipeline.ResearchPipeline` are
identical by construction. If the agent layer were deleted tomorrow, no
quantitative behaviour would change — which is the correct relationship between
an orchestration layer and the system it orchestrates.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any

from imperalx.config import AppConfig
from imperalx.llm.base import LLMProvider
from imperalx.logging import AuditLog, NullAuditLog, get_logger


class Agent(ABC):
    """One stage of the pipeline, wrapped for orchestration."""

    name: str = "abstract"
    #: What this agent is allowed to change on the shared state. Anything not
    #: listed here it must not write — checked in tests.
    writes: tuple[str, ...] = ()

    def __init__(
        self,
        config: AppConfig,
        llm: LLMProvider | None = None,
        audit: AuditLog | None = None,
    ) -> None:
        self.config = config
        self.llm = llm
        self.audit = audit or NullAuditLog()
        self.log = get_logger(f"agents.{self.name}")

    @abstractmethod
    def run(self, state: dict[str, Any]) -> dict[str, Any]:
        """Advance the shared state. Returns only the keys this agent writes."""

    def record(self, **fields: Any) -> None:
        self.audit.record(f"agent.{self.name}", **fields)

    def narrate(self, prompt_name: str, payload: dict[str, Any]) -> str | None:
        """Optional plain-language narration. Never affects a decision.

        Returns ``None`` when no LLM is configured, when the call fails, or when
        the model returns something malformed. All three are the same outcome
        from the system's point of view: the numbers are unchanged.
        """
        if self.llm is None or not self.llm.available:
            return None
        try:
            from imperalx.agents.narration import narrate

            return narrate(self.llm, self.config, prompt_name, payload)
        except Exception as exc:  # noqa: BLE001 - narration must never break a run
            self.log.warning("narration failed; continuing", error=str(exc))
            return None

    def __repr__(self) -> str:  # pragma: no cover
        return f"<{type(self).__name__} name={self.name!r}>"


__all__ = ["Agent"]
