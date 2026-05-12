"""OpenRouter client wrapper.

The pipeline calls `chat_json(stage, system, user)` — the model is resolved at
call time from Supabase settings (user-editable via the UI), or overridden by
a `MODEL_<STAGE>` environment variable for CI use.
"""
from __future__ import annotations

import json
import os
import re
from typing import Any

from openai import OpenAI

_FENCE_PREFIX_RE = re.compile(r"^\s*```(?:json)?\s*", re.IGNORECASE)
_FENCE_SUFFIX_RE = re.compile(r"\s*```\s*$")


def _strip_code_fence(text: str) -> str:
    """Strip leading ```json / ``` and trailing ``` independently.

    The two halves are removed separately so a truncated response (no closing
    fence) or one with trailing prose still gets the leading fence stripped —
    json.loads then either succeeds or raises a useful error pointing at the
    actual bad token, not at column 0.
    """
    text = _FENCE_PREFIX_RE.sub("", text, count=1)
    text = _FENCE_SUFFIX_RE.sub("", text, count=1)
    return text

_DEFAULT_MODELS: dict[str, str] = {
    "extract": "anthropic/claude-sonnet-4.6",
    "cluster": "anthropic/claude-sonnet-4.6",
    "ideate": "anthropic/claude-opus-4.7",
}

_client: OpenAI | None = None
_settings_cache: dict[str, str] | None = None


def get_client() -> OpenAI:
    """OpenAI SDK pointed at OpenRouter; lazy-init and reused across calls."""
    global _client
    if _client is None:
        _client = OpenAI(
            base_url="https://openrouter.ai/api/v1",
            api_key=os.environ["OPENROUTER_API_KEY"],
            default_headers={
                "HTTP-Referer": os.environ.get(
                    "OPENROUTER_REFERER", "https://github.com/new-wave"
                ),
                "X-Title": "New Wave",
            },
        )
    return _client


def _load_settings() -> dict[str, str]:
    """Load model settings from Supabase. Cached for the life of the process."""
    global _settings_cache
    if _settings_cache is not None:
        return _settings_cache

    if not (os.getenv("SUPABASE_URL") and os.getenv("SUPABASE_SERVICE_ROLE_KEY")):
        _settings_cache = {}
        return _settings_cache

    try:
        from supabase import create_client

        sb = create_client(
            os.environ["SUPABASE_URL"], os.environ["SUPABASE_SERVICE_ROLE_KEY"]
        )
        result = sb.table("settings").select("key,value").execute()
        _settings_cache = {
            row["key"]: row["value"]
            for row in (result.data or [])
            if row.get("value")
        }
    except Exception as e:  # noqa: BLE001
        print(f"  ! failed to load settings from Supabase: {e}")
        _settings_cache = {}

    return _settings_cache


def model_for(stage: str) -> str:
    """Resolve the model for a stage. Precedence: env > Supabase setting > default."""
    env_key = f"MODEL_{stage.upper()}"
    if os.getenv(env_key):
        return os.environ[env_key]

    key = f"model_{stage}"
    settings = _load_settings()
    if settings.get(key):
        return settings[key]

    return _DEFAULT_MODELS.get(stage, "anthropic/claude-sonnet-4.6")


def chat_json(
    stage: str,
    system: str,
    user: str,
    max_tokens: int = 8000,
) -> dict[str, Any] | None:
    """Send a chat request expecting a JSON-object response.

    Returns the parsed dict on success, or None on any failure (network, parse,
    model refusal, etc.) — caller decides whether to skip or retry.
    """
    model = model_for(stage)
    client = get_client()

    try:
        response = client.chat.completions.create(
            model=model,
            max_tokens=max_tokens,
            response_format={"type": "json_object"},
            messages=[
                {"role": "system", "content": system},
                {"role": "user", "content": user},
            ],
        )
    except Exception as e:  # noqa: BLE001
        print(f"  ! {stage} API error ({model}): {e}")
        return None

    choice = response.choices[0]
    text = (choice.message.content or "").strip()
    finish_reason = getattr(choice, "finish_reason", None)
    if finish_reason == "length":
        # Output hit the max_tokens cap — JSON will likely be truncated and
        # unparseable. Surface this clearly so callers know to bump the cap.
        print(
            f"  ! {stage} response truncated at max_tokens={max_tokens} ({model}) — "
            "consider raising max_tokens or shrinking the input"
        )
    if not text:
        print(f"  ! {stage} empty response ({model})")
        return None

    payload = _strip_code_fence(text)
    try:
        return json.loads(payload)
    except json.JSONDecodeError as e:
        print(f"  ! {stage} JSON parse error ({model}, finish_reason={finish_reason}): {e}")
        print(f"  ! first 400 chars of response: {text[:400]}")
        return None
