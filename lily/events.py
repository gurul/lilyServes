"""Event capture: turn spoken commitments into structured reminders.

"Main St. Pharmacy confirmed pickup for Friday @ 4:00 PM" — the Active
Assistance / Memory Sync feature. To keep cost and latency near zero, an LLM
extraction only runs when a cheap trigger says the sentence plausibly
contains a commitment (a time, a weekday, an appointment word).
"""
from __future__ import annotations

import json
import logging
import re

from lily.config import settings
from lily.summarizer import chat_json, get_client

log = logging.getLogger("lily.events")

_TRIGGER = re.compile(
    r"\b(?:appointment|schedule[d]?|pick\s*up|pickup|confirm(?:ed|ing)?|"
    r"reservation|visit|meeting|delivery|prescription|refill|see\s+you)\b"
    r"|\b(?:monday|tuesday|wednesday|thursday|friday|saturday|sunday|tomorrow|tonight)\b"
    r"|\b\d{1,2}(?::\d{2})?\s*(?:am|pm|a\.m\.|p\.m\.|o'?clock)\b",
    re.IGNORECASE,
)

SYSTEM_PROMPT = """You extract concrete commitments from one sentence of a phone call.
A commitment is a specific appointment, pickup, visit, delivery, or task with a who/what and ideally a when.
Respond with JSON: {"events": [{"title": "short plain description", "when": "the stated time, or empty string"}]}
Return {"events": []} if the sentence contains no concrete commitment. Never invent details."""


def has_event_trigger(text: str) -> bool:
    """Sub-millisecond gate deciding whether extraction is worth an LLM call."""
    return bool(text and _TRIGGER.search(text))


def clean_events(events: object) -> list[dict]:
    """Model output to [{"title", "when"}]: drops non-objects and entries with
    no title. A null field is empty, not the text "None"."""
    if not isinstance(events, list):
        return []
    cleaned = [
        {key: str(e.get(key) or "").strip() for key in ("title", "when")}
        for e in events if isinstance(e, dict)
    ]
    return [e for e in cleaned if e["title"]]


async def extract_events(sentence: str) -> list[dict]:
    """Extract {"title", "when"} commitments from a final transcript line.

    Callers should gate on has_event_trigger() first. Never raises.
    """
    if not sentence.strip():
        return []
    try:
        content = await chat_json(get_client(), settings.event_model, SYSTEM_PROMPT, sentence)
        return clean_events(json.loads(content or "{}").get("events"))
    except Exception as e:
        log.warning("event extraction failed: %s", e)
        return []
