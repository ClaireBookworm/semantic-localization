"""Utilities for working with depth maps."""

import numpy as np


def get_depth_at_pixel(depth_map: np.ndarray, x: int, y: int, radius: int = 5) -> float:
    """
    Get depth value at a pixel, averaging over a small region.

    Args:
        depth_map: Depth map (H, W) in meters
        x: Pixel x coordinate
        y: Pixel y coordinate
        radius: Radius to average over (default 5)

    Returns:
        Depth in meters
    """
    h, w = depth_map.shape
    x = np.clip(x, 0, w - 1)
    y = np.clip(y, 0, h - 1)

    # Get region around pixel
    y_min = max(0, y - radius)
    y_max = min(h, y + radius + 1)
    x_min = max(0, x - radius)
    x_max = min(w, x + radius + 1)

    region = depth_map[y_min:y_max, x_min:x_max]

    # Filter out invalid depths (too far, too close, or nan)
    valid = (region > 0.1) & (region < 50.0) & np.isfinite(region)

    if not np.any(valid):
        return 0.0

    return np.mean(region[valid])


def sample_depths_grid(depth_map: np.ndarray, grid_size: int = 3) -> list[tuple[int, int, float]]:
    """
    Sample depth at grid points across the image.

    Useful for estimating entity positions when you don't have bounding boxes.

    Args:
        depth_map: Depth map (H, W) in meters
        grid_size: Number of grid points per dimension

    Returns:
        List of (x, y, depth) tuples
    """
    h, w = depth_map.shape
    samples = []

    for i in range(grid_size):
        for j in range(grid_size):
            # Grid point
            y = int((i + 0.5) * h / grid_size)
            x = int((j + 0.5) * w / grid_size)

            depth = get_depth_at_pixel(depth_map, x, y)
            if depth > 0:
                samples.append((x, y, depth))

    return samples


def estimate_distance_between_regions(
    depth_map: np.ndarray,
    bbox1: tuple[int, int, int, int],
    bbox2: tuple[int, int, int, int]
) -> float:
    """
    Estimate distance between two bounding box regions.

    Uses median depth in each bbox, then computes 3D distance.

    Args:
        depth_map: Depth map (H, W)
        bbox1: First bbox (x1, y1, x2, y2)
        bbox2: Second bbox (x1, y1, x2, y2)

    Returns:
        Distance in meters
    """
    def get_region_depth(bbox):
        x1, y1, x2, y2 = bbox
        h, w = depth_map.shape
        x1, y1 = max(0, x1), max(0, y1)
        x2, y2 = min(w, x2), min(h, y2)

        region = depth_map[y1:y2, x1:x2]
        valid = (region > 0.1) & (region < 50.0)

        if not np.any(valid):
            return None

        return np.median(region[valid])

    depth1 = get_region_depth(bbox1)
    depth2 = get_region_depth(bbox2)

    if depth1 is None or depth2 is None:
        return 0.0

    # Simple approximation: assume entities are at similar viewing angle
    # More accurate would use camera intrinsics and bbox centers
    return abs(depth1 - depth2)


def get_valid_depth_stats(depth_map: np.ndarray) -> dict:
    """
    Get statistics about valid depth values in the map.

    Args:
        depth_map: Depth map (H, W)

    Returns:
        Dict with min, max, mean, median, valid_ratio
    """
    valid = (depth_map > 0.1) & (depth_map < 50.0) & np.isfinite(depth_map)

    if not np.any(valid):
        return {
            "min": 0.0,
            "max": 0.0,
            "mean": 0.0,
            "median": 0.0,
            "valid_ratio": 0.0,
            "num_valid": 0
        }

    valid_depths = depth_map[valid]

    return {
        "min": float(np.min(valid_depths)),
        "max": float(np.max(valid_depths)),
        "mean": float(np.mean(valid_depths)),
        "median": float(np.median(valid_depths)),
        "valid_ratio": float(np.sum(valid) / depth_map.size),
        "num_valid": int(np.sum(valid))
    }
