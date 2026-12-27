"""Shared OpenAI client and the post-call structured summary."""
from __future__ import annotations

import copy
import json
import logging
import os

import openai

from lily.config import settings
from lily.memory.operational import redact

log = logging.getLogger("lily.summarizer")

_client: openai.AsyncOpenAI | None = None


def get_client() -> openai.AsyncOpenAI:
    global _client
    if _client is None:
        _client = openai.AsyncOpenAI(api_key=os.environ["OPENAI_API_KEY"])
    return _client


async def chat_json(
    client: openai.AsyncOpenAI,
    model: str,
    system: str,
    user: str,
    *,
    max_tokens: int = 150,
    temperature: float = 0,
    timeout: float = 8.0,
) -> str | None:
    """One JSON-mode completion; returns the raw reply text, None when the
    reply carries none. API errors propagate. `user` is redacted here, so no
    caller text reaches the provider with card numbers or codes in it."""
    response = await client.chat.completions.create(
        model=model,
        messages=[
            {"role": "system", "content": system},
            {"role": "user", "content": redact(user)},
        ],
        temperature=temperature,
        max_tokens=max_tokens,
        response_format={"type": "json_object"},
        timeout=timeout,
    )
    try:
        return response.choices[0].message.content
    except (AttributeError, IndexError, TypeError):
        return None


SYSTEM_PROMPT = """You are Lily, a gentle call companion for an older adult. \
Given a phone call transcript (the caller's side only), produce JSON with:
- summary: 2-3 plain, simple sentences an older adult can read at a glance, emphasizing what matters
- scam_indicators: list of specific phrases/behaviors suggesting a scam (empty if none)
- risk_level: "low", "medium", or "high"
- recommended_action: one short sentence (e.g. "Hang up if they call back", "This appears legitimate")
- events: list of concrete commitments mentioned, each {"title": str, "when": str} (empty if none)
- facts: list of durable things learned about people or preferences, each \
{"kind": "person"|"preference"|"win", "content": one short sentence, "entities": [names]}. \
Use "person" for who someone is or how they relate, "preference" for how the user \
likes things done, "win" for a genuinely positive moment worth celebrating. \
Empty if nothing durable was learned.

Respond with valid JSON only."""

_FALLBACK = {
    "summary": "No transcript available.",
    "scam_indicators": [],
    "risk_level": "low",
    "recommended_action": "N/A",
    "events": [],
    "facts": [],
}


def sanitize_summary(result: dict) -> dict:
    """Enforce the summary contract on model output. json_object mode doesn't
    enforce a schema — explicit nulls and wrong-typed lists must not crash
    the finalize path."""
    for key, default in _FALLBACK.items():
        value = result.get(key)
        if value is None or not isinstance(value, type(default)):
            result[key] = copy.copy(default)
    return result


async def generate_summary(transcript_lines: list[str]) -> dict:
    """Structured post-call analysis over a PII-sanitized transcript. Never
    raises; returns a fallback dict."""
    if not transcript_lines:
        return copy.deepcopy(_FALLBACK)

    try:
        content = await chat_json(
            get_client(), settings.summary_model, SYSTEM_PROMPT, "\n".join(transcript_lines),
            max_tokens=500, temperature=0.2, timeout=20.0,
        )
        if not content:
            raise ValueError("empty model reply")
        return sanitize_summary(json.loads(content))
    except Exception as e:
        log.warning("summary generation failed: %s", e)
        return {
            **copy.deepcopy(_FALLBACK),
            "summary": "Summary unavailable — review the call transcript.",
            "risk_level": "unknown",
            "recommended_action": "Review transcript manually",
        }
