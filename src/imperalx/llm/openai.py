"""OpenAI provider.

The SDK import is deferred so nothing in ImperalX requires it. Failures are
mapped onto :class:`~imperalx.errors.LLMError` and are *never* fatal to a
trading decision — the caller degrades to no narration, because narration is
all the model is trusted with.
"""

from __future__ import annotations

from typing import Any

from imperalx.config import AppConfig, Secrets
from imperalx.errors import LLMError
from imperalx.llm.base import LLMProvider, LLMResponse
from imperalx.logging import get_logger

log = get_logger("llm.openai")


class OpenAIProvider(LLMProvider):
    """Chat completions through the official OpenAI SDK."""

    name = "openai"

    def __init__(self, config: AppConfig, secrets: Secrets | None = None) -> None:
        super().__init__(config)
        self.secrets = secrets or Secrets()
        if not self.secrets.openai_api_key:
            raise LLMError("OPENAI_API_KEY is not set")
        try:
            from openai import OpenAI
        except ImportError as exc:  # pragma: no cover - optional dependency
            raise LLMError(
                "the 'openai' package is not installed. Install with: pip install 'imperalx[llm]'"
            ) from exc
        self._client = OpenAI(
            api_key=self.secrets.openai_api_key, timeout=config.llm.timeout_seconds
        )
        self.model = self.secrets.openai_model or config.llm.model

    def complete(self, system: str, user: str, *, json_mode: bool = False) -> LLMResponse:
        kwargs: dict[str, Any] = {
            "model": self.model,
            "temperature": self.cfg.temperature,
            "max_tokens": self.cfg.max_tokens,
            "messages": [
                {"role": "system", "content": system},
                {"role": "user", "content": user},
            ],
        }
        if json_mode:
            kwargs["response_format"] = {"type": "json_object"}

        try:
            response = self._client.chat.completions.create(**kwargs)
        except Exception as exc:  # noqa: BLE001 - translated, never swallowed
            raise LLMError(f"OpenAI call failed: {exc}", model=self.model) from exc

        choice = response.choices[0] if response.choices else None
        text = (choice.message.content or "") if choice else ""
        usage = getattr(response, "usage", None)
        return LLMResponse(
            text=text,
            model=self.model,
            provider=self.name,
            tokens_used=int(getattr(usage, "total_tokens", 0) or 0),
            raw={"finish_reason": getattr(choice, "finish_reason", None) if choice else None},
        )

    @property
    def available(self) -> bool:
        return bool(self.secrets.openai_api_key)


__all__ = ["OpenAIProvider"]
