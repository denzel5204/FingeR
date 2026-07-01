"""Provider-agnostic LLM completion via OpenAI-compatible API.

This is the only module that makes direct HTTP calls to the LLM endpoint.
"""
import json

import requests

from src.config import (
    LLM_API_KEY,
    LLM_MODEL,
    LLM_CHAT_COMPLETIONS_URL,
    LOCAL_LLM_API_KEY,
    LOCAL_LLM_MODEL,
    LOCAL_LLM_CHAT_COMPLETIONS_URL,
    LOCAL_LLM_PROVIDER,
)

PROVIDER_CLOUD = "Cloud"
PROVIDER_LOCAL = "Local / Corporate"
PROVIDER_NONE = "None"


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


def get_provider_label(llm_policy: dict | None = None) -> str:
    """Return a human-readable provider label from KB policy intent only.
    Does NOT check environment configuration — only policy fields.
    Safe to call from UI without worrying about missing env vars.
    """
    if llm_policy is None:
        return PROVIDER_CLOUD
    allow_cloud = llm_policy.get("allow_cloud", False)
    allow_local = llm_policy.get("allow_local", True)
    if allow_cloud:
        return PROVIDER_CLOUD
    if allow_local:
        return PROVIDER_LOCAL
    return PROVIDER_NONE


def _validate_local_llm_config() -> None:
    """Raise PolicyBlockedError listing missing required local LLM env vars."""
    missing = []
    if not LOCAL_LLM_CHAT_COMPLETIONS_URL:
        missing.append("LOCAL_LLM_CHAT_COMPLETIONS_URL")
    if not LOCAL_LLM_MODEL:
        missing.append("LOCAL_LLM_MODEL")
    if missing:
        raise PolicyBlockedError(
            "Local/corporate LLM is allowed by policy but not configured.\n"
            "Missing:\n- " + "\n- ".join(missing)
        )


def resolve_llm_config(llm_policy: dict | None = None) -> dict:
    """Return provider config dict for generate_completion() plus provider label.

    Returns a fresh dict every call.

    Returned keys:
    - api_key
    - model
    - url
    - provider

    The ``provider`` key is metadata only and must not be passed to
    generate_completion().
    """
    if llm_policy is None:
        return {
            "api_key": LLM_API_KEY,
            "model": LLM_MODEL,
            "url": LLM_CHAT_COMPLETIONS_URL,
            "provider": PROVIDER_CLOUD,
        }

    allow_cloud = llm_policy.get("allow_cloud", False)
    allow_local = llm_policy.get("allow_local", True)

    if allow_cloud:
        ensure_cloud_llm_allowed(llm_policy)
        return {
            "api_key": LLM_API_KEY,
            "model": LLM_MODEL,
            "url": LLM_CHAT_COMPLETIONS_URL,
            "provider": PROVIDER_CLOUD,
        }

    if allow_local:
        _validate_local_llm_config()
        return {
            "api_key": LOCAL_LLM_API_KEY,
            "model": LOCAL_LLM_MODEL,
            "url": LOCAL_LLM_CHAT_COMPLETIONS_URL,
            "provider": LOCAL_LLM_PROVIDER or PROVIDER_LOCAL,
        }

    ensure_cloud_llm_allowed(llm_policy)
    raise PolicyBlockedError("No LLM provider available for this knowledge base.")


def try_resolve_llm_config(llm_policy: dict | None = None) -> dict:
    """Safe variant of resolve_llm_config() for UI display.

    Returns the same dict on success with an extra ``configured`` key
    set to True.  On PolicyBlockedError returns a dict with
    ``configured=False`` and the error message in ``details``.

    Never raises. Never makes network calls.
    """
    try:
        cfg = resolve_llm_config(llm_policy)
        return {**cfg, "configured": True}
    except PolicyBlockedError as e:
        return {
            "configured": False,
            "provider": get_provider_label(llm_policy),
            "details": str(e),
        }


def llm_transport_kwargs(provider_cfg: dict) -> dict:
    """Return only kwargs supported by generate_completion(), excluding metadata."""
    return {
        "api_key": provider_cfg.get("api_key"),
        "model": provider_cfg.get("model"),
        "url": provider_cfg.get("url"),
    }


_PROVIDER_ID_CLOUD = "cloud"
_PROVIDER_ID_LOCAL = "local"


def _build_config(provider_id: str) -> dict:
    if provider_id == _PROVIDER_ID_CLOUD:
        return {
            "api_key": LLM_API_KEY,
            "model": LLM_MODEL,
            "url": LLM_CHAT_COMPLETIONS_URL,
            "provider": PROVIDER_CLOUD,
        }
    if provider_id == _PROVIDER_ID_LOCAL:
        _validate_local_llm_config()
        return {
            "api_key": LOCAL_LLM_API_KEY,
            "model": LOCAL_LLM_MODEL,
            "url": LOCAL_LLM_CHAT_COMPLETIONS_URL,
            "provider": LOCAL_LLM_PROVIDER or PROVIDER_LOCAL,
        }
    raise ValueError(f"Unknown provider id: {provider_id}")


def resolve_llm_candidates(llm_policy: dict | None = None) -> list[dict]:
    """Return ordered list of provider configs allowed by KB policy.

    Cloud first if both allowed (backward compatible).
    Each dict has keys: api_key, model, url, provider (label).
    Returns empty list if no provider is allowed by policy.
    Never raises PolicyBlockedError — callers use list emptiness.
    """
    if llm_policy is None:
        return [_build_config(_PROVIDER_ID_CLOUD)]

    allow_cloud = llm_policy.get("allow_cloud", False)
    allow_local = llm_policy.get("allow_local", True)

    if not allow_cloud and not allow_local:
        return []

    available = []
    if allow_cloud:
        available.append(_PROVIDER_ID_CLOUD)
    if allow_local:
        try:
            _validate_local_llm_config()
            available.append(_PROVIDER_ID_LOCAL)
        except PolicyBlockedError:
            pass

    return [_build_config(pid) for pid in available]


def generate_completion(
    *,
    system_prompt: str,
    user_prompt: str,
    max_tokens: int = 1024,
    temperature: float = 0.0,
    api_key: str | None = None,
    model: str | None = None,
    url: str | None = None,
) -> str:
    """Call the configured LLM and return the answer text.

    When explicit provider kwargs (api_key, model, url) are given they
    override the module-level defaults.  This enables provider routing
    without changing the transport logic.

    Raises:
        ValueError if neither an explicit api_key nor LLM_API_KEY is set.
        RuntimeError for request errors, invalid JSON, or unexpected response shape.
    """
    effective_api_key = api_key if api_key is not None else LLM_API_KEY
    effective_model = model if model is not None else LLM_MODEL
    effective_url = url if url is not None else LLM_CHAT_COMPLETIONS_URL

    if api_key is None and not effective_api_key:
        raise ValueError(
            "LLM_API_KEY is not set. "
            "Create a .env file with LLM_API_KEY=your_key"
        )

    messages = [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": user_prompt},
    ]

    payload = {
        "model": effective_model,
        "messages": messages,
        "temperature": temperature,
        "top_p": 1,
        "max_tokens": max_tokens,
    }
    headers = {"Content-Type": "application/json"}
    if effective_api_key:
        headers["Authorization"] = f"Bearer {effective_api_key}"

    try:
        response = requests.post(
            effective_url, headers=headers, json=payload, timeout=120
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
