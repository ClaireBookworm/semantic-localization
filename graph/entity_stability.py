"""Entity stability scores for localization weighting."""

ENTITY_STABILITY_SCORES = {
    "location": 1.0,      # walls, doors, rooms - never move
    "furniture": 0.7,     # desks, tables, chairs - rarely move
    "screen": 0.6,        # monitors, TVs - semi-fixed
    "text": 0.5,          # signs, posters - semi-permanent
    "object": 0.3,        # books, cups, tools - move often
    "person": 0.0,        # people always move
}

DEFAULT_STABILITY = 0.5


def get_stability(entity_type: str) -> float:
    """Get stability score for entity type."""
    return ENTITY_STABILITY_SCORES.get(entity_type, DEFAULT_STABILITY)


def is_stable_landmark(entity_type: str, threshold: float = 0.4) -> bool:
    """Check if entity type is stable enough to use for localization."""
    return get_stability(entity_type) > threshold
