"""Helper utility functions for entity graph localization."""

import json
import re
from typing import Any


def next_entity_id_hint(roster: Any) -> str:
    """Generate next entity ID based on existing roster (e.g., E1, E2, E3...)."""
    if not isinstance(roster, list):
        return "E1"
    max_n = 0
    for e in roster:
        if not isinstance(e, dict):
            continue
        eid = e.get("id")
        if isinstance(eid, str) and eid.startswith("E"):
            tail = eid[1:]
            if tail.isdigit():
                max_n = max(max_n, int(tail))
    return f"E{max_n + 1}"


def clamp_text(text: str, max_chars: int) -> str:
    """Clamp text to maximum characters."""
    if len(text) <= max_chars:
        return text
    return text[:max_chars] + "..."


def format_timestamp(seconds: float) -> str:
    """Format seconds as MM:SS.mmm timestamp string."""
    m = int(seconds // 60)
    s = seconds - 60 * m
    return f"{m:02d}:{s:06.3f}"


def extract_json(text: str) -> dict[str, Any] | list[Any] | None:
    """
    Extract JSON from text, handling code fences and other markdown formatting.

    Args:
        text: Text that may contain JSON

    Returns:
        Parsed JSON object or None if parsing fails
    """
    # Try to find JSON in code fences first
    code_fence_pattern = r"```(?:json)?\s*(\{.*?\}|\[.*?\])\s*```"
    matches = re.findall(code_fence_pattern, text, re.DOTALL)

    if matches:
        for match in matches:
            try:
                return json.loads(match)
            except json.JSONDecodeError:
                continue

    # Try to find JSON object directly
    # Look for {...} or [...]
    json_pattern = r"(\{[^{}]*(?:\{[^{}]*\}[^{}]*)*\}|\[[^\[\]]*(?:\[[^\[\]]*\][^\[\]]*)*\])"
    matches = re.findall(json_pattern, text, re.DOTALL)

    if matches:
        for match in matches:
            try:
                return json.loads(match)
            except json.JSONDecodeError:
                continue

    # Try parsing the whole text
    try:
        return json.loads(text.strip())
    except json.JSONDecodeError:
        pass

    return None
