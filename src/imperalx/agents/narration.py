"""Loading prompts and calling the model — the only place the LLM is invoked.

Every call goes through :func:`narrate`, which loads a versioned prompt from
``llm/prompts/``, calls the model in JSON mode, and passes the result through
:func:`~imperalx.llm.base.assert_no_forbidden_fields`. A model that tries to
author ``max_loss`` is rejected here rather than trusted.
"""

from __future__ import annotations

import json
from functools import lru_cache
from pathlib import Path
from typing import Any

from imperalx.config import AppConfig
from imperalx.errors import LLMError, LLMOutputError
from imperalx.llm.base import LLMProvider, assert_no_forbidden_fields
from imperalx.logging import get_logger

log = get_logger("agents.narration")

PROMPT_DIR = Path(__file__).resolve().parent.parent / "llm" / "prompts"


@lru_cache(maxsize=16)
def load_prompt(name: str) -> str:
    path = PROMPT_DIR / f"{name}.md"
    if not path.exists():
        raise LLMError("prompt template not found", name=name, path=str(path))
    return path.read_text(encoding="utf-8")


def narrate(
    llm: LLMProvider, config: AppConfig, prompt_name: str, payload: dict[str, Any]
) -> str | None:
    """Run one narration call. Returns the headline text, or ``None``."""
    system = load_prompt(prompt_name)
    user = json.dumps(payload, default=str, indent=1)[:12_000]

    try:
        response = llm.complete(system, user, json_mode=True)
        parsed = assert_no_forbidden_fields(response.as_json(), config)
    except LLMOutputError as exc:
        log.error("model output rejected by the guardrail", prompt=prompt_name, error=str(exc))
        return None
    except LLMError as exc:
        log.warning("narration unavailable", prompt=prompt_name, error=str(exc))
        return None

    for key in ("headline", "interpretation", "summary"):
        if key in parsed and isinstance(parsed[key], str):
            return parsed[key]
    return json.dumps(parsed)[:2000]


__all__ = ["load_prompt", "narrate"]
