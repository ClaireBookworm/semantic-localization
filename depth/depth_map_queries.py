"""Helper functions for querying distances from depth maps."""

import numpy as np
from typing import Tuple, Optional


def get_distance_at_pixel(
    depth_map: np.ndarray,
    pixel_x: int,
    pixel_y: int,
    radius: int = 0
) -> Optional[float]:
    """
    Get distance at a specific pixel location from depth map.
    
    Args:
        depth_map: Depth map array (H, W) in meters
        pixel_x: X pixel coordinate
        pixel_y: Y pixel coordinate
        radius: Optional radius for averaging (0 = single pixel)
        
    Returns:
        Distance in meters, or None if invalid
    """
    h, w = depth_map.shape
    
    if not (0 <= pixel_x < w and 0 <= pixel_y < h):
        return None
    
    if radius == 0:
        depth = depth_map[pixel_y, pixel_x]
    else:
        # Average over a small region
        x_min = max(0, pixel_x - radius)
        x_max = min(w, pixel_x + radius + 1)
        y_min = max(0, pixel_y - radius)
        y_max = min(h, pixel_y + radius + 1)
        
        region = depth_map[y_min:y_max, x_min:x_max]
        # Filter out invalid depths (too large or zero)
        valid = (region > 0.1) & (region < 100.0)
        if valid.sum() == 0:
            return None
        depth = region[valid].mean()
    
    # Check if depth is valid
    if depth <= 0 or depth > 100.0:
        return None
    
    return float(depth)


def get_distance_to_region(
    depth_map: np.ndarray,
    bbox: Tuple[int, int, int, int],  # [x1, y1, x2, y2]
    method: str = "min"  # "min", "max", "mean", "median"
) -> Optional[float]:
    """
    Get distance to a region (bounding box) in the depth map.
    
    Useful for getting distance to an object/entity.
    
    Args:
        depth_map: Depth map array (H, W) in meters
        bbox: Bounding box [x1, y1, x2, y2]
        method: How to aggregate depths ("min", "max", "mean", "median")
        
    Returns:
        Distance in meters, or None if invalid
    """
    x1, y1, x2, y2 = bbox
    h, w = depth_map.shape
    
    # Clamp to image bounds
    x1 = max(0, min(x1, w))
    x2 = max(0, min(x2, w))
    y1 = max(0, min(y1, h))
    y2 = max(0, min(y2, h))
    
    if x1 >= x2 or y1 >= y2:
        return None
    
    # Extract region
    region = depth_map[y1:y2, x1:x2]
    
    # Filter valid depths
    valid = (region > 0.1) & (region < 100.0)
    if valid.sum() == 0:
        return None
    
    valid_depths = region[valid]
    
    # Aggregate based on method
    if method == "min":
        return float(valid_depths.min())
    elif method == "max":
        return float(valid_depths.max())
    elif method == "mean":
        return float(valid_depths.mean())
    elif method == "median":
        return float(np.median(valid_depths))
    else:
        raise ValueError(f"Unknown method: {method}")


def pixel_to_3d(
    pixel_x: int,
    pixel_y: int,
    depth: float,
    camera_intrinsics: dict
) -> np.ndarray:
    """
    Convert pixel coordinates + depth to 3D position.
    
    Args:
        pixel_x: X pixel coordinate
        pixel_y: Y pixel coordinate
        depth: Depth value in meters
        camera_intrinsics: Dict with 'fx', 'fy', 'cx', 'cy'
        
    Returns:
        3D position [x, y, z] in camera frame
    """
    fx = camera_intrinsics.get("fx", 525.0)
    fy = camera_intrinsics.get("fy", 525.0)
    cx = camera_intrinsics.get("cx", 319.5)
    cy = camera_intrinsics.get("cy", 239.5)
    
    x_3d = (pixel_x - cx) * depth / fx
    y_3d = (pixel_y - cy) * depth / fy
    z_3d = depth
    
    return np.array([x_3d, y_3d, z_3d])


def get_distance_from_robot_to_pixel(
    depth_map: np.ndarray,
    pixel_x: int,
    pixel_y: int,
    robot_position: Optional[np.ndarray] = None,
    camera_intrinsics: Optional[dict] = None
) -> Optional[float]:
    """
    Get distance from robot to a pixel location.
    
    If robot_position is None, returns depth at pixel (distance along Z-axis).
    If robot_position is provided, returns 3D Euclidean distance.
    
    Args:
        depth_map: Depth map array (H, W) in meters
        pixel_x: X pixel coordinate
        pixel_y: Y pixel coordinate
        robot_position: Optional robot 3D position [x, y, z]
        camera_intrinsics: Optional camera intrinsics for 3D conversion
        
    Returns:
        Distance in meters, or None if invalid
    """
    depth = get_distance_at_pixel(depth_map, pixel_x, pixel_y)
    if depth is None:
        return None
    
    # If no robot position, return depth (distance along Z-axis)
    if robot_position is None:
        return depth
    
    # Convert pixel to 3D position
    if camera_intrinsics is None:
        camera_intrinsics = {
            "fx": 525.0, "fy": 525.0,
            "cx": 320.0, "cy": 240.0
        }
    
    point_3d = pixel_to_3d(pixel_x, pixel_y, depth, camera_intrinsics)
    
    # Compute Euclidean distance
    distance = np.linalg.norm(point_3d - robot_position)
    return float(distance)


# Example usage:
if __name__ == "__main__":
    # Example: Query distance from depth map
    # depth_map = ...  # Your depth map from lidar processing
    
    # # Get distance at specific pixel
    # distance = get_distance_at_pixel(depth_map, 320, 240)
    # print(f"Distance at center: {distance}m")
    
    # # Get distance to a region (e.g., detected object)
    # bbox = [100, 100, 200, 200]  # [x1, y1, x2, y2]
    # distance = get_distance_to_region(depth_map, bbox, method="mean")
    # print(f"Distance to object: {distance}m")
    
    # # Get 3D distance from robot to pixel
    # robot_pos = np.array([0.0, 0.0, 0.0])
    # distance = get_distance_from_robot_to_pixel(
    #     depth_map, 320, 240, robot_pos
    # )
    # print(f"3D distance: {distance}m")
    pass

