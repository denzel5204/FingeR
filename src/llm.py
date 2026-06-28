"""Provider-agnostic LLM completion via OpenAI-compatible API.

This is the only module that makes direct HTTP calls to the LLM endpoint.
"""
import json

import requests

from src.config import LLM_API_KEY, LLM_CHAT_COMPLETIONS_URL, LLM_MODEL


class PolicyBlockedError(RuntimeError):
    """Raised when an LLM call is blocked by knowledge base policy."""


def ensure_cloud_llm_allowed(llm_policy: dict | None = None) -> None:
    """Raise PolicyBlockedError if cloud LLM usage is disabled by policy.

    Args:
        llm_policy: KB config's llm_policy dict, or None for backward
                    compatibility (no check performed).

    Raises:
        PolicyBlockedError: If allow_cloud is not True.
    """
    if llm_policy is None:
        return
    allow_cloud = llm_policy.get("allow_cloud", False)
    if allow_cloud is not True:
        raise PolicyBlockedError(
            "Cloud LLM is disabled for this knowledge base by policy. "
            "Local/corporate model routing is planned but not implemented yet."
        )


def generate_completion(
    *,
    system_prompt: str,
    user_prompt: str,
    max_tokens: int = 1024,
    temperature: float = 0.0,
) -> str:
    """Call the configured LLM and return the answer text.

    Raises:
        ValueError if LLM_API_KEY is not set.
        RuntimeError for request errors, invalid JSON, or unexpected response shape.
    """
    if not LLM_API_KEY:
        raise ValueError(
            "LLM_API_KEY is not set. "
            "Create a .env file with LLM_API_KEY=your_key"
        )

    messages = [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": user_prompt},
    ]

    payload = {
        "model": LLM_MODEL,
        "messages": messages,
        "temperature": temperature,
        "top_p": 1,
        "max_tokens": max_tokens,
    }
    headers = {
        "Authorization": f"Bearer {LLM_API_KEY}",
        "Content-Type": "application/json",
    }

    try:
        response = requests.post(
            LLM_CHAT_COMPLETIONS_URL, headers=headers, json=payload, timeout=120
        )
        response.raise_for_status()
        data = response.json()
    except requests.RequestException as e:
        raise RuntimeError(f"LLM API request failed — {e}") from e
    except json.JSONDecodeError as e:
        raise RuntimeError("Invalid JSON response from LLM API") from e

    try:
        answer = data["choices"][0]["message"]["content"]
    except (KeyError, IndexError, TypeError) as e:
        raise RuntimeError(f"Unexpected API response structure: {e}") from e

    return answer.strip()
