"""
Example showing how to use lidar data with the entity graph localization system.

This demonstrates:
1. Converting lidar point clouds to depth maps
2. Converting 2D lidar scans to depth maps
3. Integrating with the main pipeline
"""

import numpy as np
from typing import Iterator

from lidar_adapter import LidarFrame, LidarDepthCamera
from main import EntityGraphLocalizationSystem


# ========== Example 1: Using 3D Lidar (Point Cloud) ==========

class PointCloudDataSource:
    """
    Example data source for 3D lidar (point clouds).

    Replace this with your actual data source (ROS topics, rosbag, files, etc.)
    """

    def __init__(self, data_path: str):
        """
        Initialize point cloud data source.

        Args:
            data_path: Path to your lidar data (rosbag, folder of files, etc.)
        """
        self.data_path = data_path
        self.frame_idx = 0

    def open(self):
        """Open the data source."""
        # TODO: Open your data source (rosbag, files, etc.)
        pass

    def close(self):
        """Close the data source."""
        # TODO: Close your data source
        pass

    def __iter__(self) -> Iterator[LidarFrame]:
        """
        Yield lidar frames.

        Each frame should have:
        - RGB image from camera
        - Point cloud in camera frame (N, 3) with [x, y, z]
        """
        # TODO: Replace with actual data loading
        # This is a placeholder example

        while self.frame_idx < 100:  # Example: 100 frames
            # Load your data here
            # Example: read from rosbag, load from files, etc.

            # For demonstration, create dummy data
            rgb_image = np.random.randint(0, 255, (480, 640, 3), dtype=np.uint8)

            # Example: Random point cloud (replace with actual lidar data)
            # Points should be in camera frame: x=right, y=down, z=forward
            num_points = 10000
            point_cloud = np.random.randn(num_points, 3) * 2.0  # Random points
            point_cloud[:, 2] += 5.0  # Shift forward (z=5m)

            yield LidarFrame(
                index=self.frame_idx,
                timestamp_s=self.frame_idx * 0.1,  # 10 Hz
                rgb=rgb_image,
                point_cloud=point_cloud,
                ranges=None,
                angles=None
            )

            self.frame_idx += 1


# ========== Example 2: Using 2D Lidar (Planar Scan) ==========

class Lidar2DDataSource:
    """
    Example data source for 2D lidar (planar scans).

    Common on mobile robots (SICK, Hokuyo, etc.)
    """

    def __init__(self, data_path: str):
        """
        Initialize 2D lidar data source.

        Args:
            data_path: Path to your lidar data
        """
        self.data_path = data_path
        self.frame_idx = 0

    def open(self):
        """Open the data source."""
        # TODO: Open your data source
        pass

    def close(self):
        """Close the data source."""
        # TODO: Close your data source
        pass

    def __iter__(self) -> Iterator[LidarFrame]:
        """
        Yield lidar frames with 2D scans.

        Each frame should have:
        - RGB image from camera
        - Ranges array (N,) in meters
        - Angles array (N,) in radians (0 = forward, increases CCW)
        """
        while self.frame_idx < 100:  # Example: 100 frames
            # Load your data here

            # For demonstration, create dummy data
            rgb_image = np.random.randint(0, 255, (480, 640, 3), dtype=np.uint8)

            # Example: 270-degree scan, 1-degree resolution
            num_rays = 270
            angles = np.linspace(-np.pi * 0.75, np.pi * 0.75, num_rays)
            ranges = np.random.uniform(0.5, 10.0, num_rays)  # Random distances

            yield LidarFrame(
                index=self.frame_idx,
                timestamp_s=self.frame_idx * 0.1,
                rgb=rgb_image,
                point_cloud=None,
                ranges=ranges,
                angles=angles
            )

            self.frame_idx += 1


# ========== Example 3: ROS Integration ==========

def create_ros_lidar_source(topic_rgb: str, topic_lidar: str):
    """
    Example: Create a lidar data source from ROS topics.

    Requires: pip install rclpy sensor-msgs-py

    Args:
        topic_rgb: RGB image topic (e.g., "/camera/image_raw")
        topic_lidar: Lidar topic (e.g., "/scan" or "/velodyne_points")

    Returns:
        Iterator yielding LidarFrame objects
    """
    try:
        import rclpy
        from sensor_msgs.msg import Image, LaserScan, PointCloud2
        from cv_bridge import CvBridge
        import sensor_msgs_py.point_cloud2 as pc2
    except ImportError:
        raise ImportError(
            "ROS integration requires: pip install rclpy sensor-msgs-py cv-bridge3"
        )

    class ROSLidarSource:
        """ROS-based lidar data source."""

        def __init__(self):
            rclpy.init()
            self.node = rclpy.create_node('lidar_localization')
            self.bridge = CvBridge()
            self.latest_rgb = None
            self.latest_lidar = None
            self.frame_idx = 0

            # Subscribe to topics
            self.rgb_sub = self.node.create_subscription(
                Image, topic_rgb, self._rgb_callback, 10
            )
            self.lidar_sub = self.node.create_subscription(
                LaserScan, topic_lidar, self._lidar_callback, 10
            )

        def _rgb_callback(self, msg):
            self.latest_rgb = self.bridge.imgmsg_to_cv2(msg, "rgb8")

        def _lidar_callback(self, msg):
            # For LaserScan (2D lidar)
            if isinstance(msg, LaserScan):
                ranges = np.array(msg.ranges)
                angles = np.arange(msg.angle_min, msg.angle_max, msg.angle_increment)
                self.latest_lidar = {"ranges": ranges, "angles": angles}
            # For PointCloud2 (3D lidar)
            elif isinstance(msg, PointCloud2):
                points = pc2.read_points(msg, field_names=("x", "y", "z"))
                point_cloud = np.array(list(points))
                self.latest_lidar = {"point_cloud": point_cloud}

        def __iter__(self):
            import time
            while rclpy.ok():
                rclpy.spin_once(self.node, timeout_sec=0.1)

                if self.latest_rgb is not None and self.latest_lidar is not None:
                    # Create LidarFrame
                    if "point_cloud" in self.latest_lidar:
                        # 3D lidar
                        frame = LidarFrame(
                            index=self.frame_idx,
                            timestamp_s=time.time(),
                            rgb=self.latest_rgb,
                            point_cloud=self.latest_lidar["point_cloud"],
                        )
                    else:
                        # 2D lidar
                        frame = LidarFrame(
                            index=self.frame_idx,
                            timestamp_s=time.time(),
                            rgb=self.latest_rgb,
                            ranges=self.latest_lidar["ranges"],
                            angles=self.latest_lidar["angles"],
                        )

                    self.frame_idx += 1
                    yield frame

        def open(self):
            pass

        def close(self):
            self.node.destroy_node()
            rclpy.shutdown()

    return ROSLidarSource()


# ========== Usage Examples ==========

def example_3d_lidar():
    """Example: Use 3D lidar with the localization system."""
    # Create your data source
    data_source = PointCloudDataSource("path/to/data")

    # Create lidar depth camera
    lidar_camera = LidarDepthCamera(
        lidar_data_source=data_source,
        image_width=640,
        image_height=480,
        camera_intrinsics={
            "fx": 525.0,
            "fy": 525.0,
            "cx": 320.0,
            "cy": 240.0
        },
        lidar_type="3d"
    )

    # Create VLM query function (see example_usage.py)
    from example_usage import example_vlm_query_claude
    vlm_fn = example_vlm_query_claude

    # Use with the main system
    # Note: We'll manually create the system components to use our custom camera
    from entity_detector import EntityDetector
    from entity_graph import EntityGraph
    from localizer import Localizer

    entity_graph = EntityGraph(db_path="./lidar_graph.db")
    entity_detector = EntityDetector(vlm_query_fn=vlm_fn)
    localizer = Localizer(entity_graph, entity_detector)

    # Process frames
    with lidar_camera:
        for i, depth_frame in enumerate(lidar_camera.frames()):
            if i >= 100:  # Process 100 frames
                break

            print(f"\n--- Frame {i} ---")

            # Detect entities
            entities = entity_detector.detect(
                depth_frame.rgb,
                depth_frame.depth,
                camera_intrinsics={
                    "fx": 525.0, "fy": 525.0,
                    "cx": 320.0, "cy": 240.0
                }
            )

            print(f"Detected {len(entities)} entities")

            # Update graph
            entity_graph.update_from_frame(
                entities,
                robot_position=None,
                timestamp=depth_frame.timestamp_s
            )

            # Localize
            position, matched = localizer.localize(entities)
            if position is not None:
                print(f"Position: {position}, Matched: {matched}")

    # Save database
    entity_graph.save()
    entity_graph.close()


def example_2d_lidar():
    """Example: Use 2D lidar with the localization system."""
    data_source = Lidar2DDataSource("path/to/data")

    lidar_camera = LidarDepthCamera(
        lidar_data_source=data_source,
        image_width=640,
        image_height=480,
        lidar_type="2d"  # Important: set to "2d"
    )

    # Rest is the same as 3D example...
    print("2D lidar example - similar to 3D but uses planar scans")


if __name__ == "__main__":
    import sys

    if len(sys.argv) < 2:
        print("Usage:")
        print("  python lidar_example.py 3d    # Run 3D lidar example")
        print("  python lidar_example.py 2d    # Run 2D lidar example")
        sys.exit(1)

    if sys.argv[1] == "3d":
        example_3d_lidar()
    elif sys.argv[1] == "2d":
        example_2d_lidar()
    else:
        print(f"Unknown example: {sys.argv[1]}")
