"""
Integration examples for odometry data sources.

Shows how to integrate odometry from:
- ROS topics
- Wheel encoders
- IMU data
- Visual odometry
"""

import numpy as np
from typing import Optional, Tuple

from odometry import Odometry, OdometryReading


class OdometryIntegrator:
    """Helper for integrating various odometry sources."""

    def __init__(self, odometry: Odometry):
        """
        Initialize odometry integrator.

        Args:
            odometry: Odometry instance to update
        """
        self.odometry = odometry
        self.last_timestamp: Optional[float] = None
        self.last_encoder_values: Optional[np.ndarray] = None

    def update_from_wheel_encoders(
        self,
        left_encoder: float,
        right_encoder: float,
        wheel_radius: float,
        wheel_base: float,
        timestamp: float,
        ticks_per_revolution: int = 1024
    ) -> None:
        """
        Update odometry from wheel encoder readings.

        Args:
            left_encoder: Left wheel encoder ticks
            right_encoder: Right wheel encoder ticks
            wheel_radius: Wheel radius in meters
            wheel_base: Distance between wheels in meters
            timestamp: Current timestamp
            ticks_per_revolution: Encoder ticks per wheel revolution
        """
        if not self.odometry.initialized:
            self.odometry.initialize(np.zeros(3))
            self.last_encoder_values = np.array([left_encoder, right_encoder])
            self.last_timestamp = timestamp
            return

        if self.last_encoder_values is None or self.last_timestamp is None:
            self.last_encoder_values = np.array([left_encoder, right_encoder])
            self.last_timestamp = timestamp
            return

        # Calculate wheel movements
        delta_left = (left_encoder - self.last_encoder_values[0]) / ticks_per_revolution
        delta_right = (right_encoder - self.last_encoder_values[1]) / ticks_per_revolution

        # Convert to linear distances
        dist_left = delta_left * 2 * np.pi * wheel_radius
        dist_right = delta_right * 2 * np.pi * wheel_radius

        # Calculate robot motion (differential drive model)
        dist_center = (dist_left + dist_right) / 2.0
        delta_theta = (dist_right - dist_left) / wheel_base

        # Get current orientation
        current_theta = 0.0
        if self.odometry.current_orientation is not None:
            current_theta = self.odometry.current_orientation[2]  # yaw

        # Calculate position change in robot frame
        dx_robot = dist_center * np.cos(delta_theta / 2.0)
        dy_robot = dist_center * np.sin(delta_theta / 2.0)

        # Transform to world frame
        dx_world = dx_robot * np.cos(current_theta) - dy_robot * np.sin(current_theta)
        dy_world = dx_robot * np.sin(current_theta) + dy_robot * np.cos(current_theta)

        # Update odometry
        delta_position = np.array([dx_world, dy_world, 0.0])
        delta_orientation = np.array([0.0, 0.0, delta_theta])

        self.odometry.update(delta_position, delta_orientation, timestamp)

        # Save for next iteration
        self.last_encoder_values = np.array([left_encoder, right_encoder])
        self.last_timestamp = timestamp

    def update_from_velocity(
        self,
        linear_velocity: np.ndarray,
        angular_velocity: Optional[np.ndarray],
        timestamp: float
    ) -> None:
        """
        Update odometry from velocity measurements.

        Args:
            linear_velocity: Linear velocity [vx, vy, vz] in m/s
            angular_velocity: Angular velocity [wx, wy, wz] in rad/s
            timestamp: Current timestamp
        """
        if not self.odometry.initialized:
            self.odometry.initialize(np.zeros(3))
            self.last_timestamp = timestamp
            return

        if self.last_timestamp is None:
            self.last_timestamp = timestamp
            return

        # Calculate time delta
        dt = timestamp - self.last_timestamp
        if dt <= 0:
            return

        # Integrate velocity to get position change
        delta_position = linear_velocity * dt

        delta_orientation = None
        if angular_velocity is not None:
            delta_orientation = angular_velocity * dt

        self.odometry.update(delta_position, delta_orientation, timestamp)
        self.last_timestamp = timestamp

    def update_from_pose(
        self,
        position: np.ndarray,
        orientation: Optional[np.ndarray],
        timestamp: float
    ) -> None:
        """
        Update odometry from absolute pose (e.g., from SLAM, GPS+IMU).

        Args:
            position: Absolute position [x, y, z]
            orientation: Absolute orientation [roll, pitch, yaw] or quaternion
            timestamp: Current timestamp
        """
        if not self.odometry.initialized:
            self.odometry.initialize(position, orientation)
            self.last_timestamp = timestamp
            return

        # Calculate delta from last position
        last_pos = self.odometry.current_position
        if last_pos is not None:
            delta_position = position - last_pos
        else:
            delta_position = np.zeros(3)

        delta_orientation = None
        if orientation is not None and self.odometry.current_orientation is not None:
            delta_orientation = orientation - self.odometry.current_orientation

        self.odometry.update(delta_position, delta_orientation, timestamp)
        self.last_timestamp = timestamp


# ========== ROS Integration ==========

def create_ros_odometry_integrator(odom_topic: str = "/odom") -> OdometryIntegrator:
    """
    Create odometry integrator from ROS topic.

    Requires: pip install rclpy nav-msgs-py

    Args:
        odom_topic: ROS odometry topic (e.g., "/odom")

    Returns:
        OdometryIntegrator that subscribes to the topic
    """
    try:
        import rclpy
        from nav_msgs.msg import Odometry as OdometryMsg
        from tf_transformations import euler_from_quaternion
    except ImportError:
        raise ImportError(
            "ROS odometry integration requires: pip install rclpy nav-msgs-py"
        )

    odometry = Odometry()
    integrator = OdometryIntegrator(odometry)

    class ROSOdometryNode:
        """ROS node for odometry integration."""

        def __init__(self):
            rclpy.init()
            self.node = rclpy.create_node('odometry_integrator')
            self.sub = self.node.create_subscription(
                OdometryMsg,
                odom_topic,
                self._callback,
                10
            )

        def _callback(self, msg: OdometryMsg):
            # Extract position
            position = np.array([
                msg.pose.pose.position.x,
                msg.pose.pose.position.y,
                msg.pose.pose.position.z
            ])

            # Extract orientation (convert quaternion to Euler)
            q = msg.pose.pose.orientation
            roll, pitch, yaw = euler_from_quaternion([q.x, q.y, q.z, q.w])
            orientation = np.array([roll, pitch, yaw])

            # Update integrator
            timestamp = msg.header.stamp.sec + msg.header.stamp.nanosec * 1e-9
            integrator.update_from_pose(position, orientation, timestamp)

        def spin(self):
            """Process ROS messages."""
            rclpy.spin_once(self.node, timeout_sec=0.01)

        def shutdown(self):
            """Shutdown ROS node."""
            self.node.destroy_node()
            rclpy.shutdown()

    ros_node = ROSOdometryNode()
    integrator.ros_node = ros_node  # Attach for easy access
    return integrator


# ========== Example Usage ==========

def example_wheel_encoder_odometry():
    """Example: Integrate wheel encoder data."""
    odometry = Odometry()
    integrator = OdometryIntegrator(odometry)

    # Robot parameters (example: TurtleBot-like robot)
    wheel_radius = 0.033  # 33mm wheels
    wheel_base = 0.160  # 160mm between wheels
    ticks_per_rev = 1024  # Encoder resolution

    # Simulate encoder readings
    left_ticks = 0
    right_ticks = 0

    for i in range(100):
        # Simulate robot moving forward
        left_ticks += 10
        right_ticks += 10

        timestamp = i * 0.1  # 10 Hz

        integrator.update_from_wheel_encoders(
            left_encoder=left_ticks,
            right_encoder=right_ticks,
            wheel_radius=wheel_radius,
            wheel_base=wheel_base,
            timestamp=timestamp,
            ticks_per_revolution=ticks_per_rev
        )

        position = odometry.get_position()
        if position is not None:
            print(f"Frame {i}: Position = {position}")


def example_velocity_odometry():
    """Example: Integrate velocity measurements."""
    odometry = Odometry()
    integrator = OdometryIntegrator(odometry)

    # Simulate velocity measurements
    for i in range(100):
        # Robot moving forward at 0.5 m/s
        linear_velocity = np.array([0.5, 0.0, 0.0])
        angular_velocity = np.array([0.0, 0.0, 0.1])  # Slight turn

        timestamp = i * 0.1

        integrator.update_from_velocity(
            linear_velocity=linear_velocity,
            angular_velocity=angular_velocity,
            timestamp=timestamp
        )

        position = odometry.get_position()
        if position is not None:
            print(f"Frame {i}: Position = {position}")


def example_fusion_with_entity_localization():
    """Example: Fuse odometry with entity-based localization."""
    from entity_graph import EntityGraph
    from entity_detector import EntityDetector
    from localizer import Localizer

    # Set up components
    odometry = Odometry()
    odometry.initialize(np.array([0.0, 0.0, 0.0]))

    entity_graph = EntityGraph()
    entity_detector = EntityDetector()
    localizer = Localizer(entity_graph, entity_detector)

    integrator = OdometryIntegrator(odometry)

    # Simulation loop
    for i in range(100):
        # 1. Update odometry from sensors
        linear_velocity = np.array([0.5, 0.0, 0.0])
        integrator.update_from_velocity(
            linear_velocity=linear_velocity,
            angular_velocity=None,
            timestamp=i * 0.1
        )

        odom_position = odometry.get_position()
        print(f"\nFrame {i}")
        print(f"  Odometry estimate: {odom_position}")

        # 2. Try entity-based localization (when entities are visible)
        # entities = entity_detector.detect(rgb_image, depth_map)
        # entity_position, matched = localizer.localize(entities, odom_position)

        # For demo, simulate entity localization every 10 frames
        if i % 10 == 0:
            # Simulate entity-based position (with some noise)
            entity_position = odom_position + np.random.randn(3) * 0.1
            confidence = 0.9

            # 3. Fuse odometry with entity localization
            fused_position = odometry.fuse_with_entity_localization(
                entity_position=entity_position,
                confidence=confidence,
                alpha=0.7  # Trust entity more
            )
            print(f"  Entity estimate: {entity_position}")
            print(f"  Fused estimate: {fused_position}")


if __name__ == "__main__":
    import sys

    if len(sys.argv) < 2:
        print("Usage:")
        print("  python odometry_integration.py encoders  # Wheel encoder example")
        print("  python odometry_integration.py velocity  # Velocity example")
        print("  python odometry_integration.py fusion    # Fusion example")
        sys.exit(1)

    if sys.argv[1] == "encoders":
        example_wheel_encoder_odometry()
    elif sys.argv[1] == "velocity":
        example_velocity_odometry()
    elif sys.argv[1] == "fusion":
        example_fusion_with_entity_localization()
    else:
        print(f"Unknown example: {sys.argv[1]}")
