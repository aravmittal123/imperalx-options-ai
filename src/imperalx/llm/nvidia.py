"""NVIDIA Nemotron LLM provider.

Uses NVIDIA's OpenAI-compatible inference endpoint.
The provider is responsible only for language-model
reasoning/narration. It never writes quantitative
trading values into the ImperalX pipeline.
"""

from __future__ import annotations

from typing import Any

from imperalx.config import AppConfig, Secrets
from imperalx.errors import LLMError
from imperalx.llm.base import LLMProvider, LLMResponse
from imperalx.logging import get_logger

log = get_logger("llm.nvidia")


class NVIDIAProvider(LLMProvider):
    """NVIDIA Nemotron provider through the OpenAI-compatible SDK."""

    name = "nvidia"

    DEFAULT_BASE_URL = "https://integrate.api.nvidia.com/v1"
    DEFAULT_MODEL = "nvidia/nemotron-3-ultra-550b-a55b"

    def __init__(
        self,
        config: AppConfig,
        secrets: Secrets | None = None,
    ) -> None:
        super().__init__(config)

        self.secrets = secrets or Secrets()

        if not self.secrets.nvidia_api_key:
            raise LLMError("NVIDIA_API_KEY is not set")

        try:
            from openai import OpenAI
        except ImportError as exc:
            raise LLMError(
                "the 'openai' package is not installed. "
                "Install with: pip install 'imperalx[llm]'"
            ) from exc

        self.base_url = (
            self.secrets.nvidia_base_url
            or self.DEFAULT_BASE_URL
        )

        self.model = (
            self.secrets.nvidia_model
            or self.DEFAULT_MODEL
        )

        self._client = OpenAI(
            api_key=self.secrets.nvidia_api_key,
            base_url=self.base_url,
            timeout=config.llm.timeout_seconds,
        )

    def complete(
        self,
        system: str,
        user: str,
        *,
        json_mode: bool = False,
    ) -> LLMResponse:
        kwargs: dict[str, Any] = {
            "model": self.model,
            "temperature": self.cfg.temperature,
            "max_tokens": self.cfg.max_tokens,
            "messages": [
                {
                    "role": "system",
                    "content": system,
                },
                {
                    "role": "user",
                    "content": user,
                },
            ],
        }

        # NVIDIA's endpoint supports OpenAI-compatible JSON mode.
        if json_mode:
            kwargs["response_format"] = {
                "type": "json_object"
            }

        try:
            response = self._client.chat.completions.create(
                **kwargs
            )
        except Exception as exc:  # noqa: BLE001
            raise LLMError(
                f"NVIDIA call failed: {exc}",
                model=self.model,
            ) from exc

        choice = (
            response.choices[0]
            if response.choices
            else None
        )

        text = (
            choice.message.content or ""
            if choice
            else ""
        )

        usage = getattr(response, "usage", None)

        return LLMResponse(
            text=text,
            model=self.model,
            provider=self.name,
            tokens_used=int(
                getattr(
                    usage,
                    "total_tokens",
                    0,
                )
                or 0
            ),
            raw={
                "finish_reason": (
                    getattr(
                        choice,
                        "finish_reason",
                        None,
                    )
                    if choice
                    else None
                ),
            },
        )

    @property
    def available(self) -> bool:
        return bool(self.secrets.nvidia_api_key)


__all__ = ["NVIDIAProvider"]