"""Prompt building functions for VLM queries."""

import json
from typing import Any

from utils.helpers import clamp_text, next_entity_id_hint


# JSON schema for entity detection responses
ENTITY_DETECTION_SCHEMA = {
    "type": "object",
    "properties": {
        "entities_present": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "id": {"type": "string"},
                    "confidence": {"type": "number", "minimum": 0, "maximum": 1},
                },
                "required": ["id"],
            },
        },
        "new_entities": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "id": {"type": "string"},
                    "type": {
                        "type": "string",
                        "enum": ["person", "object", "screen", "text", "location", "other"],
                    },
                    "descriptor": {"type": "string"},
                },
                "required": ["id", "type", "descriptor"],
            },
        },
        "relations": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "type": {"type": "string"},
                    "subject": {"type": "string"},
                    "object": {"type": "string"},
                    "confidence": {"type": "number", "minimum": 0, "maximum": 1},
                    "evidence": {"type": "array", "items": {"type": "string"}},
                    "notes": {"type": "string"},
                },
                "required": ["type", "subject", "object"],
            },
        },
        "confidence": {"type": "number", "minimum": 0, "maximum": 1},
    },
    "required": ["new_entities"],
}


def build_entity_detection_prompt(
    *,
    entity_roster: list[dict[str, Any]],
    rolling_summary: str = "",
) -> str:
    """
    Build VLM prompt for detecting entities in an image.

    Args:
        entity_roster: List of known entities with IDs and descriptors
        rolling_summary: Optional summary of what has been seen before

    Returns:
        Formatted prompt string
    """
    next_id = next_entity_id_hint(entity_roster)

    # System instructions
    system_context = """You analyze images to extract entities and their relationships.
You must stay grounded in what is visible.
Do not identify real people or guess names/identities; describe people anonymously.
Extract general entities (people, objects, screens, text, locations) and relations between them.
Use stable entity IDs like E1, E2 based on the provided roster."""

    # Main prompt
    prompt = f"""{system_context}

Existing entity roster (may be empty):
{json.dumps(entity_roster, ensure_ascii=False)}

Rolling summary so far (may be empty):
{clamp_text(str(rolling_summary), 1500)}

Task:
1) Identify which existing roster entities appear in this image.
2) Add any new salient entities (people/objects/screens/text/locations) with a short grounded descriptor.
3) Extract grounded relations/events between entities (e.g., looks_at, holds, uses, near, on_top_of).

New entity IDs must start at: {next_id}

Rules (important):
- You MUST stay grounded in what is visible in the provided image.
- You MUST NOT mention any entity ID unless it appears in the provided roster OR you include it in new_entities in this same output.
- If the roster is empty, introduce any salient entities you reference (start with E1, E2, ...).
- Only include spatial relations if you can clearly see them in the image.

Output JSON ONLY with this schema:
{{
  "entities_present": [{{"id": "E1", "confidence": 0.0-1.0}}],
  "new_entities": [{{"id": "E3", "type": "person|object|screen|text|location|other", "descriptor": "..."}}],
  "relations": [
    {{
      "type": "looks_at|holds|uses|near|on_top_of|next_to|in_front_of|behind|other",
      "subject": "E1",
      "object": "E2",
      "confidence": 0.0-1.0,
      "evidence": ["what you see in the image"],
      "notes": "short, grounded"
    }}
  ],
  "confidence": 0.0-1.0
}}
"""
    return prompt


def build_distance_estimation_prompt(
    *,
    entity_a_descriptor: str,
    entity_a_id: str,
    entity_b_descriptor: str,
    entity_b_id: str,
) -> str:
    """
    Build prompt for estimating distance between two entities.

    Args:
        entity_a_descriptor: Description of first entity
        entity_a_id: ID of first entity
        entity_b_descriptor: Description of second entity
        entity_b_id: ID of second entity

    Returns:
        Formatted prompt string for distance estimation
    """
    prompt = f"""Look at this image and estimate the distance between these two entities:

Entity A: {entity_a_descriptor} (ID: {entity_a_id})
Entity B: {entity_b_descriptor} (ID: {entity_b_id})

Provide:
1. Distance category: "near" (< 1m), "medium" (1-3m), or "far" (> 3m)
2. Approximate distance in meters (best guess)
3. Confidence: 0.0-1.0 (how certain are you?)

Respond in this format:
category: [near/medium/far]
distance_m: [number]
confidence: [0.0-1.0]
reasoning: [brief explanation]"""
    return prompt


def build_batch_distance_estimation_prompt(
    entity_pairs: list[tuple[dict[str, Any], dict[str, Any]]],
) -> str:
    """
    Build prompt for estimating distances between multiple entity pairs in one call.

    Args:
        entity_pairs: List of (entity_a, entity_b) tuples, each entity is a dict with 'id' and 'descriptor'

    Returns:
        Formatted prompt string for batched distance estimation
    """
    pairs_text = []
    for i, (entity_a, entity_b) in enumerate(entity_pairs, 1):
        pairs_text.append(
            f"Pair {i}:\n"
            f"  Entity A: {entity_a['descriptor']} (ID: {entity_a['id']})\n"
            f"  Entity B: {entity_b['descriptor']} (ID: {entity_b['id']})"
        )

    prompt = f"""Look at this image and estimate the distances between the following entity pairs:

{chr(10).join(pairs_text)}

For each pair, provide:
1. Distance category: "near" (< 1m), "medium" (1-3m), or "far" (> 3m)
2. Approximate distance in meters (best guess)
3. Confidence: 0.0-1.0 (how certain are you?)

Respond in this format (one block per pair):
Pair 1:
category: [near/medium/far]
distance_m: [number]
confidence: [0.0-1.0]

Pair 2:
category: [near/medium/far]
distance_m: [number]
confidence: [0.0-1.0]

(etc.)"""
    return prompt


def build_localization_prompt(
    *,
    detected_entities: list[str],
    known_entities: dict[str, str],
) -> str:
    """
    Build prompt for identifying which detected entities match known entities.

    Args:
        detected_entities: List of entity descriptors from current frame
        known_entities: Dict mapping entity IDs to descriptors

    Returns:
        Formatted prompt string
    """
    known_list = "\n".join([f"- {eid}: {desc}" for eid, desc in known_entities.items()])

    prompt = f"""You are helping localize a robot by matching detected entities to known entities in a database.

Known entities in the database:
{known_list}

Detected entities in current frame:
{chr(10).join([f"- {desc}" for desc in detected_entities])}

For each detected entity, determine if it matches a known entity. Consider:
- Visual similarity in description
- Semantic similarity (e.g., "red chair" might match "crimson seat")
- Spatial context if available

Output JSON with matches:
{{
  "matches": [
    {{
      "detected_descriptor": "detected entity description",
      "matched_id": "E1",
      "matched_descriptor": "known entity description",
      "confidence": 0.0-1.0,
      "reasoning": "why this is a match"
    }}
  ]
}}

Only include matches where confidence >= 0.5.
"""
    return prompt
