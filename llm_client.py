"""
llm_client.py — OpenRouter LLM wrapper.

Uses the openai SDK pointed at https://openrouter.ai/api/v1.
Every call is logged as one JSON line to llm_calls.jsonl.
"""

import hashlib
import json
import os
import re
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Union

from openai import OpenAI, APIError, RateLimitError

# ---------------------------------------------------------------------------
# Module-level configuration (pipeline.py sets LOG_PATH before calling)
# ---------------------------------------------------------------------------

LOG_PATH: str = "llm_calls.jsonl"
OUTPUT_DIR: str = "."

_client: OpenAI | None = None


def _get_client() -> OpenAI:
    global _client
    if _client is None:
        api_key = os.environ.get("OPENROUTER_API_KEY", "")
        if not api_key:
            raise EnvironmentError(
                "OPENROUTER_API_KEY environment variable is not set. "
                "Copy .env.example to .env and add your key."
            )
        _client = OpenAI(
            base_url="https://openrouter.ai/api/v1",
            api_key=api_key,
        )
    return _client


def _model() -> str:
    return os.environ.get("LLM_MODEL", "openai/gpt-4o")


# ---------------------------------------------------------------------------
# JSON extraction
# ---------------------------------------------------------------------------

def extract_json(text: str) -> dict:
    """
    Extract a JSON object from LLM response text.

    Tries in order:
      1. Parse the whole response as JSON.
      2. Extract from a ```json … ``` code fence.
      3. Find the outermost { … } span.
    """
    stripped = text.strip()

    # Attempt 1: direct parse
    try:
        return json.loads(stripped)
    except json.JSONDecodeError:
        pass

    # Attempt 2: code fence
    fence_match = re.search(r"```(?:json)?\s*\n([\s\S]*?)\n```", stripped)
    if fence_match:
        try:
            return json.loads(fence_match.group(1))
        except json.JSONDecodeError:
            pass

    # Attempt 3: outermost braces
    start = stripped.find("{")
    end = stripped.rfind("}")
    if start != -1 and end != -1 and end > start:
        try:
            return json.loads(stripped[start : end + 1])
        except json.JSONDecodeError:
            pass

    raise ValueError(
        f"Could not extract valid JSON from LLM response.\n"
        f"Response preview: {text[:400]}"
    )


# ---------------------------------------------------------------------------
# Logging
# ---------------------------------------------------------------------------

def _append_log(entry: dict) -> None:
    log_path = Path(OUTPUT_DIR) / LOG_PATH
    with open(log_path, "a", encoding="utf-8") as fh:
        fh.write(json.dumps(entry, ensure_ascii=False) + "\n")


# ---------------------------------------------------------------------------
# Main call interface
# ---------------------------------------------------------------------------

def call(
    stage: str,
    prompt: str,
    input_artifacts: list[str],
    output_artifact: str,
    expect_json: bool = True,
    max_retries: int = 3,
) -> Union[dict, str]:
    """
    Make a single LLM call via OpenRouter and log it.

    Parameters
    ----------
    stage:            Pipeline stage name (goes into llm_calls.jsonl).
    prompt:           Full prompt text (user turn).
    input_artifacts:  List of artifact filenames consumed by this call.
    output_artifact:  Artifact filename this call will produce.
    expect_json:      If True, parse and return a dict; else return raw string.
    max_retries:      Number of retry attempts on transient API errors.

    Returns
    -------
    dict if expect_json=True, str otherwise.
    """
    prompt_hash = "sha256:" + hashlib.sha256(prompt.encode("utf-8")).hexdigest()
    model = _model()
    client = _get_client()

    messages = [
        {
            "role": "system",
            "content": (
                "You are a precise analyst. Follow instructions exactly. "
                "Return only what is asked — no preamble, no explanation outside "
                "the requested format."
            ),
        },
        {"role": "user", "content": prompt},
    ]

    last_exc: Exception | None = None
    for attempt in range(max_retries):
        try:
            response = client.chat.completions.create(
                model=model,
                messages=messages,
                temperature=0.1,
                timeout=120,
            )
            content: str = response.choices[0].message.content or ""
            break
        except (RateLimitError, APIError) as exc:
            last_exc = exc
            if attempt < max_retries - 1:
                wait = 2 ** attempt
                print(f"       [LLM] Attempt {attempt + 1} failed ({exc}), retrying in {wait}s…")
                time.sleep(wait)
            else:
                raise RuntimeError(
                    f"LLM call failed after {max_retries} attempts: {exc}"
                ) from exc

    # Log the call
    log_entry = {
        "stage": stage,
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "provider": "openrouter",
        "model": model,
        "prompt_hash": prompt_hash,
        "input_artifacts": input_artifacts,
        "output_artifact": output_artifact,
    }
    _append_log(log_entry)

    if expect_json:
        return extract_json(content)
    return content
