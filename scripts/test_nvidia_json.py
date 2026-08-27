from __future__ import annotations

from imperalx.config import get_config, get_secrets
from imperalx.llm.base import build_llm


def main() -> None:
    print("=" * 60)
    print("ImperalX NVIDIA LLM JSON Test")
    print("=" * 60)

    # Load configuration and secrets from .env
    config = get_config("paper")
    secrets = get_secrets()

    print(f"Configured LLM provider: {secrets.llm_provider}")
    print(f"NVIDIA key configured: {bool(secrets.nvidia_api_key)}")
    print(f"NVIDIA model: {secrets.nvidia_model}")
    print()

    # Build the SAME LLM provider ImperalX uses
    llm = build_llm(config, secrets)

    print(f"Actual provider loaded: {llm.name}")
    print(f"Health check: {llm.health_check()}")
    print()

    if llm.name != "nvidia":
        raise RuntimeError(
            f"Expected NVIDIA provider, but loaded: {llm.name}"
        )

    # Ask NVIDIA for JSON
    response = llm.complete(
        system=(
            "You are a test component inside ImperalX. "
            "Return only a JSON object. "
            "Do not include trading numbers, risk values, "
            "quotes, Greeks, position sizes, or P&L."
        ),
        user=(
            "State your role in one sentence. "
            "Use this exact JSON structure: "
            '{"role":"..."}'
        ),
        json_mode=True,
    )

    print("Raw model response:")
    print(response.text)
    print()

    # Parse through ImperalX's own JSON parser
    parsed = response.as_json()

    print("Parsed JSON:")
    print(parsed)
    print()

    print(f"Provider: {response.provider}")
    print(f"Model: {response.model}")
    print(f"Tokens used: {response.tokens_used}")
    print()

    if "role" not in parsed:
        raise RuntimeError(
            "JSON response does not contain the expected 'role' field."
        )

    print("✅ NVIDIA JSON TEST PASSED")


if __name__ == "__main__":
    main()