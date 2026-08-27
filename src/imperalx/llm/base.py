"""LLM provider abstraction, and the guardrail that keeps it out of the numbers.

Spec §24 divides the work sharply. The LLM may interpret events, explain a
decision, summarise research and help orchestrate. It may **not** compute P&L,
compute risk, invent quotes or Greeks, or size a position.

That division is enforced structurally rather than by prompt instruction:

* the LLM is never given a code path that writes to a
  :class:`~imperalx.strategies.models.StrategyCandidate` — every numeric field on
  one is produced by the payoff engine from real quotes;
* :func:`assert_no_forbidden_fields` rejects any model output that so much as
  mentions a forbidden field, so a model that tries is caught rather than
  trusted;
* the whole system runs with ``LLM_DISABLED=true`` and loses only narration.

A prompt asking a model to behave is a request. A design in which misbehaviour
has no effect is a guarantee.
"""

from __future__ import annotations

import json
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any

from imperalx.config import AppConfig
from imperalx.errors import LLMError, LLMOutputError
from imperalx.logging import get_logger

log = get_logger("llm")


@dataclass(frozen=True, slots=True)
class LLMResponse:
    text: str
    model: str
    provider: str
    tokens_used: int = 0
    raw: dict[str, Any] = field(default_factory=dict)

    def as_json(self) -> dict[str, Any]:
        """Parse the response as JSON, raising a structured error on failure."""
        blob = self.text.strip()
        if blob.startswith("```"):
            blob = blob.split("```")[1]
            blob = blob[4:] if blob.lower().startswith("json") else blob
        try:
            parsed = json.loads(blob)
        except json.JSONDecodeError as exc:
            raise LLMOutputError(
                "model output was not valid JSON", provider=self.provider, error=str(exc)
            ) from exc
        if not isinstance(parsed, dict):
            raise LLMOutputError("expected a JSON object", got=type(parsed).__name__)
        return parsed


class LLMProvider(ABC):
    """Base class for language-model backends."""

    name: str = "abstract"

    def __init__(self, config: AppConfig) -> None:
        self.config = config
        self.cfg = config.llm

    @abstractmethod
    def complete(self, system: str, user: str, *, json_mode: bool = False) -> LLMResponse: ...

    @property
    def available(self) -> bool:
        return True

    def health_check(self) -> dict[str, Any]:
        return {"provider": self.name, "model": self.cfg.model, "available": self.available}


class DisabledLLMProvider(LLMProvider):
    """A deterministic stub used when no LLM is configured.

    Not a degraded mode in any way that matters: every quantitative path in
    ImperalX runs identically with this provider installed. What is lost is
    narration — plain-language explanation of a decision the system reached
    without the model's help.
    """

    name = "disabled"

    def complete(self, system: str, user: str, *, json_mode: bool = False) -> LLMResponse:
        payload = (
            json.dumps({"available": False, "note": "LLM disabled; no narration generated"})
            if json_mode
            else "LLM narration is disabled. Every quantitative result above was computed "
            "deterministically and is unaffected."
        )
        return LLMResponse(text=payload, model="none", provider=self.name)

    @property
    def available(self) -> bool:
        return False


def assert_no_forbidden_fields(payload: dict[str, Any], config: AppConfig) -> dict[str, Any]:
    """Reject model output that touches a field the LLM may not author.

    ``llm.forbidden_output_fields`` lists them: ``max_loss``, ``max_profit``,
    ``break_even``, ``greeks``, ``quotes``, ``position_size``, ``risk_approved``.
    Nothing downstream reads these from an LLM response — this check exists so
    that an attempt is loud rather than silent, and so the guarantee is tested
    rather than assumed.
    """
    forbidden = set(config.llm.forbidden_output_fields)
    present = _keys_in(payload) & forbidden
    if present:
        raise LLMOutputError(
            "model output contains fields the LLM is not permitted to author",
            fields=sorted(present),
            allowed_role="interpretation and explanation only (spec §24)",
        )
    return payload


def _keys_in(payload: Any, depth: int = 0) -> set[str]:
    if depth > 6 or not isinstance(payload, dict):
        return set()
    keys = set(payload)
    for value in payload.values():
        if isinstance(value, dict):
            keys |= _keys_in(value, depth + 1)
        elif isinstance(value, list):
            for item in value:
                keys |= _keys_in(item, depth + 1)
    return keys


def build_llm(
    config: AppConfig,
    secrets: Any = None,
) -> LLMProvider:
    """Build the configured LLM provider.

    Falls back to the disabled provider if credentials
    are missing or the provider is unavailable.
    """
    from imperalx.config import Secrets

    sec = (
        secrets
        if isinstance(secrets, Secrets)
        else Secrets()
    )

    provider = sec.llm_provider or config.llm.provider

    # ---------------------------------------------------------
    # OpenAI
    # ---------------------------------------------------------
    if provider == "openai":
        if not sec.openai_api_key or sec.llm_disabled:
            log.info(
                "OpenAI credentials unavailable; "
                "narration disabled"
            )
            return DisabledLLMProvider(config)

        try:
            from imperalx.llm.openai import OpenAIProvider

            return OpenAIProvider(config, sec)

        except LLMError as exc:
            log.warning(
                "OpenAI unavailable; narration disabled",
                error=str(exc),
            )
            return DisabledLLMProvider(config)

    # ---------------------------------------------------------
    # NVIDIA
    # ---------------------------------------------------------
    if provider == "nvidia":
        if not sec.nvidia_api_key or sec.llm_disabled:
            log.info(
                "NVIDIA credentials unavailable; "
                "narration disabled"
            )
            return DisabledLLMProvider(config)

        try:
            from imperalx.llm.nvidia import NVIDIAProvider

            return NVIDIAProvider(config, sec)

        except LLMError as exc:
            log.warning(
                "NVIDIA unavailable; narration disabled",
                error=str(exc),
            )
            return DisabledLLMProvider(config)

    # ---------------------------------------------------------
    # Unknown
    # ---------------------------------------------------------
    log.warning(
        "unknown LLM provider; narration disabled",
        provider=provider,
    )

    return DisabledLLMProvider(config)

__all__ = [
    "DisabledLLMProvider",
    "LLMProvider",
    "LLMResponse",
    "assert_no_forbidden_fields",
    "build_llm",
]