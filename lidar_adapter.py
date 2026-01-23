"""Lidar adapter for converting lidar/point cloud data to depth maps."""

from dataclasses import dataclass
from typing import Iterator, Optional

import numpy as np

from depth_camera import DepthFrame


@dataclass
class LidarFrame:
    """Raw lidar frame data."""
    index: int
    timestamp_s: float
    rgb: np.ndarray  # RGB image from camera
    point_cloud: np.ndarray  # Point cloud (N, 3) in camera frame [x, y, z]
    # OR for 2D lidar:
    ranges: Optional[np.ndarray] = None  # 2D lidar ranges (N,) in meters
    angles: Optional[np.ndarray] = None  # 2D lidar angles (N,) in radians


class LidarDepthAdapter:
    """
    Adapter that converts lidar/point cloud data to depth maps.

    Supports:
    - 3D lidar (point clouds)
    - 2D lidar (planar scans)
    """

    def __init__(
        self,
        image_width: int = 640,
        image_height: int = 480,
        camera_intrinsics: Optional[dict] = None,
        lidar_type: str = "3d"  # "3d" or "2d"
    ):
        """
        Initialize lidar depth adapter.

        Args:
            image_width: Width of RGB image
            image_height: Height of RGB image
            camera_intrinsics: Camera intrinsics {"fx", "fy", "cx", "cy"}
            lidar_type: "3d" for point cloud, "2d" for planar scan
        """
        self.image_width = image_width
        self.image_height = image_height
        self.lidar_type = lidar_type

        # Camera intrinsics (focal length and principal point)
        if camera_intrinsics is None:
            camera_intrinsics = {
                "fx": 525.0,
                "fy": 525.0,
                "cx": image_width / 2.0,
                "cy": image_height / 2.0,
            }
        self.intrinsics = camera_intrinsics

    def point_cloud_to_depth_map(
        self,
        point_cloud: np.ndarray,
        rgb_image: Optional[np.ndarray] = None
    ) -> np.ndarray:
        """
        Convert 3D point cloud to depth map by projecting to image plane.

        Args:
            point_cloud: Point cloud array (N, 3) with [x, y, z] in camera frame
            rgb_image: Optional RGB image for size reference

        Returns:
            Depth map (H, W) in meters
        """
        # Use image dimensions
        h = self.image_height
        w = self.image_width
        if rgb_image is not None:
            h, w = rgb_image.shape[:2]

        # Initialize depth map with large values (far away)
        depth_map = np.full((h, w), 100.0, dtype=np.float32)

        # Project each point to image coordinates
        fx = self.intrinsics["fx"]
        fy = self.intrinsics["fy"]
        cx = self.intrinsics["cx"]
        cy = self.intrinsics["cy"]

        # Filter points behind camera (z > 0)
        valid = point_cloud[:, 2] > 0.1  # At least 10cm away
        points = point_cloud[valid]

        if len(points) == 0:
            return depth_map

        # Project to image plane: u = fx * x/z + cx, v = fy * y/z + cy
        x, y, z = points[:, 0], points[:, 1], points[:, 2]
        u = (fx * x / z + cx).astype(int)
        v = (fy * y / z + cy).astype(int)

        # Keep points within image bounds
        valid_pixels = (u >= 0) & (u < w) & (v >= 0) & (v < h)
        u = u[valid_pixels]
        v = v[valid_pixels]
        z = z[valid_pixels]

        # Set depth values (use minimum depth if multiple points project to same pixel)
        for pixel_u, pixel_v, depth_z in zip(u, v, z):
            if depth_z < depth_map[pixel_v, pixel_u]:
                depth_map[pixel_v, pixel_u] = depth_z

        return depth_map

    def lidar_2d_to_depth_map(
        self,
        ranges: np.ndarray,
        angles: np.ndarray,
        lidar_height: float = 0.0,
        lidar_tilt: float = 0.0,
        rgb_image: Optional[np.ndarray] = None
    ) -> np.ndarray:
        """
        Convert 2D lidar scan to depth map.

        Assumes lidar is mounted horizontally or with known tilt angle.

        Args:
            ranges: Array of range measurements (N,) in meters
            angles: Array of angles (N,) in radians (0 = forward, increases CCW)
            lidar_height: Height of lidar above camera (meters)
            lidar_tilt: Tilt angle of lidar (radians, positive = tilted up)
            rgb_image: Optional RGB image for size reference

        Returns:
            Depth map (H, W) in meters
        """
        # Use image dimensions
        h = self.image_height
        w = self.image_width
        if rgb_image is not None:
            h, w = rgb_image.shape[:2]

        # Initialize depth map
        depth_map = np.full((h, w), 100.0, dtype=np.float32)

        # Convert 2D lidar to 3D points in camera frame
        # Lidar coordinate system: x forward, y left, z up
        # Camera coordinate system: x right, y down, z forward

        # Filter valid ranges
        valid = (ranges > 0.1) & (ranges < 50.0)  # 10cm to 50m
        ranges = ranges[valid]
        angles = angles[valid]

        if len(ranges) == 0:
            return depth_map

        # Convert polar to Cartesian (lidar frame)
        x_lidar = ranges * np.cos(angles + lidar_tilt)  # Forward
        y_lidar = ranges * np.sin(angles + lidar_tilt)  # Left
        z_lidar = np.full_like(ranges, lidar_height)  # Height above camera

        # Transform to camera frame (camera: x=right, y=down, z=forward)
        x_cam = -y_lidar  # Lidar left = camera -right
        y_cam = -z_lidar  # Lidar up = camera -down
        z_cam = x_lidar   # Lidar forward = camera forward

        # Create point cloud
        point_cloud = np.stack([x_cam, y_cam, z_cam], axis=1)

        # Project to depth map
        return self.point_cloud_to_depth_map(point_cloud, rgb_image)

    def create_depth_frame(self, lidar_frame: LidarFrame) -> DepthFrame:
        """
        Convert LidarFrame to DepthFrame.

        Args:
            lidar_frame: Raw lidar data with RGB and lidar measurements

        Returns:
            DepthFrame compatible with the rest of the system
        """
        # Choose conversion method based on lidar type
        if self.lidar_type == "3d" and lidar_frame.point_cloud is not None:
            depth_map = self.point_cloud_to_depth_map(
                lidar_frame.point_cloud,
                lidar_frame.rgb
            )
        elif self.lidar_type == "2d" and lidar_frame.ranges is not None and lidar_frame.angles is not None:
            depth_map = self.lidar_2d_to_depth_map(
                lidar_frame.ranges,
                lidar_frame.angles,
                rgb_image=lidar_frame.rgb
            )
        else:
            raise ValueError(
                f"Cannot create depth map: lidar_type={self.lidar_type}, "
                f"has point_cloud={lidar_frame.point_cloud is not None}, "
                f"has ranges={lidar_frame.ranges is not None}"
            )

        # Create camera intrinsics matrix
        fx = self.intrinsics["fx"]
        fy = self.intrinsics["fy"]
        cx = self.intrinsics["cx"]
        cy = self.intrinsics["cy"]
        intrinsics_matrix = np.array([
            [fx, 0, cx],
            [0, fy, cy],
            [0, 0, 1]
        ], dtype=np.float32)

        return DepthFrame(
            index=lidar_frame.index,
            timestamp_s=lidar_frame.timestamp_s,
            rgb=lidar_frame.rgb,
            depth=depth_map,
            camera_intrinsics=intrinsics_matrix
        )


class LidarDepthCamera:
    """
    Wrapper that makes lidar data look like a depth camera.

    Use this to integrate with the existing EntityGraphLocalizationSystem.
    """

    def __init__(
        self,
        lidar_data_source,  # Your custom lidar data source
        image_width: int = 640,
        image_height: int = 480,
        camera_intrinsics: Optional[dict] = None,
        lidar_type: str = "3d"
    ):
        """
        Initialize lidar-based depth camera.

        Args:
            lidar_data_source: Your data source that yields LidarFrame objects
            image_width: Width of RGB images
            image_height: Height of RGB images
            camera_intrinsics: Camera intrinsics dict
            lidar_type: "3d" for point clouds, "2d" for planar scans
        """
        self.lidar_data_source = lidar_data_source
        self.adapter = LidarDepthAdapter(
            image_width=image_width,
            image_height=image_height,
            camera_intrinsics=camera_intrinsics,
            lidar_type=lidar_type
        )

    def open(self) -> None:
        """Open the lidar data source."""
        if hasattr(self.lidar_data_source, "open"):
            self.lidar_data_source.open()

    def close(self) -> None:
        """Close the lidar data source."""
        if hasattr(self.lidar_data_source, "close"):
            self.lidar_data_source.close()

    def __enter__(self) -> "LidarDepthCamera":
        self.open()
        return self

    def __exit__(self, *_: object) -> None:
        self.close()

    def frames(self) -> Iterator[DepthFrame]:
        """
        Yield depth frames converted from lidar data.

        Yields:
            DepthFrame with RGB and depth map from lidar
        """
        for lidar_frame in self.lidar_data_source:
            depth_frame = self.adapter.create_depth_frame(lidar_frame)
            yield depth_frame

    def get_3d_position(
        self,
        pixel_x: int,
        pixel_y: int,
        depth: float,
        intrinsics: Optional[np.ndarray] = None
    ) -> np.ndarray:
        """Convert pixel + depth to 3D position."""
        # Use adapter's intrinsics if not provided
        if intrinsics is None:
            fx = self.adapter.intrinsics["fx"]
            fy = self.adapter.intrinsics["fy"]
            cx = self.adapter.intrinsics["cx"]
            cy = self.adapter.intrinsics["cy"]
        else:
            fx = intrinsics[0, 0]
            fy = intrinsics[1, 1]
            cx = intrinsics[0, 2]
            cy = intrinsics[1, 2]

        x = (pixel_x - cx) * depth / fx
        y = (pixel_y - cy) * depth / fy
        z = depth

        return np.array([x, y, z])
