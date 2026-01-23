"""Depth camera interface for acquiring RGB and depth data."""

from collections.abc import Iterator
from dataclasses import dataclass
from typing import Optional

import cv2
import numpy as np


@dataclass
class DepthFrame:
    """Frame with RGB and depth data."""
    index: int
    timestamp_s: float
    rgb: np.ndarray  # RGB image, shape (H, W, 3)
    depth: np.ndarray  # Depth map, shape (H, W), values in meters
    camera_intrinsics: Optional[np.ndarray] = None  # 3x3 camera matrix


class DepthCamera:
    """Interface for depth camera (RealSense, simulated, etc.)."""

    def __init__(self, source: int = 0):
        """
        Initialize depth camera.
        
        Args:
            source: Camera index or device path
        """
        self.source = source
        self._cap: Optional[cv2.VideoCapture] = None
        self._frame_idx = 0
        self._start_time: Optional[float] = None

    def open(self) -> None:
        """Open the depth camera."""
        # TODO: Implement actual depth camera initialization
        # For now, simulate with regular camera
        self._cap = cv2.VideoCapture(self.source)
        if not self._cap.isOpened():
            raise RuntimeError(f"Cannot open depth camera: {self.source}")
        self._frame_idx = 0
        import time
        self._start_time = time.time()

    def close(self) -> None:
        """Close the depth camera."""
        if self._cap:
            self._cap.release()
            self._cap = None

    def __enter__(self) -> "DepthCamera":
        self.open()
        return self

    def __exit__(self, *_: object) -> None:
        self.close()

    def frames(self) -> Iterator[DepthFrame]:
        """
        Yield depth frames with RGB and depth data.
        
        Yields:
            DepthFrame with RGB image and depth map
        """
        if not self._cap or self._start_time is None:
            raise RuntimeError("Call open() first or use context manager")

        import time
        
        while True:
            ret, bgr = self._cap.read()
            if not ret:
                break

            # Convert BGR to RGB
            rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
            
            # TODO: Get actual depth data from depth camera
            # For simulation, create a mock depth map
            h, w = rgb.shape[:2]
            depth = self._simulate_depth(h, w)

            now = time.time()
            ts = now - self._start_time

            yield DepthFrame(
                index=self._frame_idx,
                timestamp_s=ts,
                rgb=rgb,
                depth=depth,
            )
            self._frame_idx += 1

    def _simulate_depth(self, height: int, width: int) -> np.ndarray:
        """Simulate depth map (for testing without actual depth camera)."""
        # Create a simple depth gradient for simulation
        depth = np.ones((height, width), dtype=np.float32) * 2.0  # 2 meters default
        # Add some variation
        y, x = np.ogrid[:height, :width]
        depth += 0.5 * np.sin(x / width * np.pi) + 0.3 * np.sin(y / height * np.pi)
        return depth

    def get_3d_position(
        self, 
        pixel_x: int, 
        pixel_y: int, 
        depth: float,
        intrinsics: Optional[np.ndarray] = None
    ) -> np.ndarray:
        """
        Convert pixel coordinates + depth to 3D position.
        
        Args:
            pixel_x: X pixel coordinate
            pixel_y: Y pixel coordinate
            depth: Depth value at pixel (meters)
            intrinsics: Camera intrinsics matrix (3x3). If None, uses defaults.
            
        Returns:
            3D position [x, y, z] in camera frame
        """
        if intrinsics is None:
            # Default intrinsics (should be calibrated for real camera)
            fx = fy = 500.0  # focal length in pixels
            cx = 320.0  # principal point x
            cy = 240.0  # principal point y
        else:
            fx = intrinsics[0, 0]
            fy = intrinsics[1, 1]
            cx = intrinsics[0, 2]
            cy = intrinsics[1, 2]

        x = (pixel_x - cx) * depth / fx
        y = (pixel_y - cy) * depth / fy
        z = depth

        return np.array([x, y, z])

