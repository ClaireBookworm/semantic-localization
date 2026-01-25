"""Response parsing functions for VLM outputs."""

from typing import Any

from utils.helpers import extract_json


def parse_batch_distance_response(
    response: str, entity_pairs: list[tuple[dict[str, Any], dict[str, Any]]]
) -> list[dict[str, Any]]:
    """
    Parse batched distance estimation response.

    Args:
        response: VLM response text
        entity_pairs: Original entity pairs used in the prompt

    Returns:
        List of dicts with keys: entity_a_id, entity_b_id, category, distance_m, confidence
    """
    results = []
    lines = response.strip().split("\n")

    current_pair_idx = None
    category = None
    distance_m = None
    confidence = 0.5

    for line in lines:
        line = line.strip()

        # Check for pair marker
        if line.startswith("Pair "):
            # Save previous pair if exists
            if current_pair_idx is not None and category:
                entity_a, entity_b = entity_pairs[current_pair_idx]
                results.append(
                    {
                        "entity_a_id": entity_a["id"],
                        "entity_b_id": entity_b["id"],
                        "category": category,
                        "distance_m": distance_m,
                        "confidence": confidence,
                    }
                )

            # Start new pair
            try:
                pair_num = int(line.split()[1].rstrip(":"))
                current_pair_idx = pair_num - 1  # Convert to 0-indexed
                category = None
                distance_m = None
                confidence = 0.5
            except (IndexError, ValueError):
                continue

        # Parse distance fields
        elif line.startswith("category:"):
            category = line.split(":", 1)[1].strip().lower()
        elif line.startswith("distance_m:"):
            try:
                distance_m = float(line.split(":", 1)[1].strip())
            except (ValueError, IndexError):
                pass
        elif line.startswith("confidence:"):
            try:
                confidence = float(line.split(":", 1)[1].strip())
            except (ValueError, IndexError):
                pass

    # Save last pair
    if current_pair_idx is not None and category and current_pair_idx < len(entity_pairs):
        entity_a, entity_b = entity_pairs[current_pair_idx]
        results.append(
            {
                "entity_a_id": entity_a["id"],
                "entity_b_id": entity_b["id"],
                "category": category,
                "distance_m": distance_m,
                "confidence": confidence,
            }
        )

    return results


def parse_entity_detection_response(response_text: str) -> dict[str, Any]:
    """
    Parse VLM response for entity detection.

    Args:
        response_text: Raw text response from VLM

    Returns:
        Parsed dictionary with defaults filled in. If parsing fails, returns
        a dict with "_error" key instead of raising.
    """
    # Try to extract JSON (handles code fences)
    parsed = extract_json(response_text)
    if parsed is None:
        return {
            "entities_present": [],
            "new_entities": [],
            "relations": [],
            "confidence": 0.0,
            "_error": f"Failed to parse JSON from response: {response_text[:200]}...",
        }

    # Ensure we return a dict (extract_json can return a list)
    if isinstance(parsed, list):
        return {
            "entities_present": [],
            "new_entities": [],
            "relations": [],
            "confidence": 0.0,
            "_error": f"Unexpected list response: {parsed}",
        }

    # Ensure it's a dict
    if not isinstance(parsed, dict):
        return {
            "entities_present": [],
            "new_entities": [],
            "relations": [],
            "confidence": 0.0,
            "_error": f"Expected dict, got {type(parsed)}: {parsed}",
        }

    # Fill in defaults for missing fields
    if "entities_present" not in parsed:
        parsed["entities_present"] = []
    if "new_entities" not in parsed:
        parsed["new_entities"] = []
    if "relations" not in parsed:
        parsed["relations"] = []
    if "confidence" not in parsed:
        parsed["confidence"] = 1.0

    return parsed


def parse_localization_response(response_text: str) -> list[dict[str, Any]]:
    """
    Parse VLM response for entity matching/localization.

    Args:
        response_text: Raw text response from VLM

    Returns:
        List of match dictionaries
    """
    parsed = extract_json(response_text)
    if parsed is None:
        return []

    if isinstance(parsed, dict) and "matches" in parsed:
        return parsed["matches"]

    return []


def parse_distance_response(response_text: str) -> dict[str, Any]:
    """
    Parse single distance estimation response.

    Args:
        response_text: VLM response text

    Returns:
        Dict with keys: category, distance_m, confidence, reasoning
    """
    result = {
        "category": None,
        "distance_m": None,
        "confidence": 0.5,
        "reasoning": "",
    }

    lines = response_text.strip().split("\n")
    for line in lines:
        line = line.strip()

        if line.startswith("category:"):
            result["category"] = line.split(":", 1)[1].strip().lower()
        elif line.startswith("distance_m:"):
            try:
                result["distance_m"] = float(line.split(":", 1)[1].strip())
            except (ValueError, IndexError):
                pass
        elif line.startswith("confidence:"):
            try:
                result["confidence"] = float(line.split(":", 1)[1].strip())
            except (ValueError, IndexError):
                pass
        elif line.startswith("reasoning:"):
            result["reasoning"] = line.split(":", 1)[1].strip()

    return result
