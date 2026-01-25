"""Odometry module for tracking robot motion (optional)."""

from dataclasses import dataclass
from typing import Optional

import numpy as np


@dataclass
class OdometryReading:
    """Single odometry reading."""
    timestamp: float
    position: np.ndarray  # [x, y, z]
    orientation: Optional[np.ndarray] = None  # [roll, pitch, yaw] or quaternion
    velocity: Optional[np.ndarray] = None  # [vx, vy, vz]


class Odometry:
    """
    Odometry tracker for robot motion.
    
    This is optional - entity graph localization can work without it,
    but odometry can help with:
    - Smoothing between entity-based localizations
    - Dead reckoning when no entities are visible
    - Fusing with entity-based estimates
    """

    def __init__(self):
        """Initialize odometry tracker."""
        self.current_position: Optional[np.ndarray] = None
        self.current_orientation: Optional[np.ndarray] = None
        self.last_reading: Optional[OdometryReading] = None
        self.initialized = False

    def initialize(self, position: np.ndarray, orientation: Optional[np.ndarray] = None) -> None:
        """
        Initialize odometry with starting position.
        
        Args:
            position: Initial 3D position [x, y, z]
            orientation: Optional initial orientation
        """
        self.current_position = position.copy()
        self.current_orientation = orientation.copy() if orientation is not None else None
        self.initialized = True

    def update(
        self, 
        delta_position: np.ndarray,
        delta_orientation: Optional[np.ndarray] = None,
        timestamp: float = 0.0
    ) -> None:
        """
        Update odometry with relative motion.
        
        Args:
            delta_position: Change in position [dx, dy, dz]
            delta_orientation: Optional change in orientation
            timestamp: Timestamp of the reading
        """
        if not self.initialized:
            raise RuntimeError("Odometry not initialized. Call initialize() first.")

        if self.current_position is None:
            self.current_position = np.zeros(3)

        self.current_position += delta_position

        if delta_orientation is not None:
            if self.current_orientation is None:
                self.current_orientation = delta_orientation.copy()
            else:
                # Simple addition for Euler angles (not ideal, but simple)
                # In practice, use quaternions or rotation matrices
                self.current_orientation += delta_orientation

        self.last_reading = OdometryReading(
            timestamp=timestamp,
            position=self.current_position.copy(),
            orientation=self.current_orientation.copy() if self.current_orientation is not None else None
        )

    def get_position(self) -> Optional[np.ndarray]:
        """Get current estimated position."""
        return self.current_position.copy() if self.current_position is not None else None

    def reset(self) -> None:
        """Reset odometry."""
        self.current_position = None
        self.current_orientation = None
        self.last_reading = None
        self.initialized = False

    def fuse_with_entity_localization(
        self,
        entity_position: np.ndarray,
        confidence: float = 1.0,
        alpha: float = 0.5
    ) -> np.ndarray:
        """
        Fuse odometry estimate with entity-based localization.
        
        Args:
            entity_position: Position estimate from entity localization
            confidence: Confidence in entity-based estimate [0, 1]
            alpha: Fusion weight (higher = trust entity more)
            
        Returns:
            Fused position estimate
        """
        if not self.initialized or self.current_position is None:
            return entity_position

        # Weighted average based on confidence
        effective_alpha = alpha * confidence
        fused = (
            effective_alpha * entity_position + 
            (1 - effective_alpha) * self.current_position
        )

        # Update odometry with fused estimate
        self.current_position = fused

        return fused

