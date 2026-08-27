from __future__ import annotations

from openai import OpenAI

from imperalx.config import get_secrets


def main() -> None:
    secrets = get_secrets()

    if not secrets.nvidia_api_key:
        raise RuntimeError(
            "NVIDIA_API_KEY is not loaded from .env"
        )

    client = OpenAI(
        api_key=secrets.nvidia_api_key,
        base_url=secrets.nvidia_base_url,
    )

    response = client.chat.completions.create(
        model=secrets.nvidia_model,
        messages=[
            {
                "role": "user",
                "content": (
                    "Reply with exactly: "
                    "IMPERALX NVIDIA TEST PASSED"
                ),
            }
        ],
        temperature=0,
        max_tokens=50,
    )

    print(f"Model: {response.model}")

    text = (
        response.choices[0].message.content
        if response.choices
        else ""
    )

    print(f"Response: {text}")

    if "IMPERALX NVIDIA TEST PASSED" not in text:
        raise RuntimeError(
            "NVIDIA API responded, but the expected "
            "test phrase was not returned."
        )

    print("NVIDIA API: PASS")


if __name__ == "__main__":
    main()