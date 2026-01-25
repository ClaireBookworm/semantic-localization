"""
Lidar pickle file reader for loading lidar data from pickle files.

Reads pickle files from a directory structure like:
  unitree_office_walk/
    lidar/
      00000.pkl
      00001.pkl
      ...
"""

import pickle
from pathlib import Path
from typing import Iterator, Optional, List
import numpy as np

from lidar_adapter import LidarFrame


class LidarPickleReader:
    """
    Reads lidar data from pickle files in a directory.

    Expected pickle file format:
    {
        'timestamp': float,
        'point_cloud': np.ndarray (N, 3),  # For 3D lidar
        # OR
        'ranges': np.ndarray (N,),         # For 2D lidar
        'angles': np.ndarray (N,),         # For 2D lidar

        # Optional fields:
        'rgb': np.ndarray (H, W, 3),      # RGB image if available
        'frame_index': int,
    }
    """

    def __init__(
        self,
        lidar_dir: str,
        rgb_dir: Optional[str] = None,
        lidar_type: str = "3d",
        sort_files: bool = True
    ):
        """
        Initialize lidar pickle reader.

        Args:
            lidar_dir: Directory containing lidar pickle files
            rgb_dir: Optional directory containing RGB images (if not in lidar pickles)
            lidar_type: "3d" for point clouds, "2d" for planar scans
            sort_files: Whether to sort files by name (default True)
        """
        self.lidar_dir = Path(lidar_dir)
        self.rgb_dir = Path(rgb_dir) if rgb_dir else None
        self.lidar_type = lidar_type
        self.sort_files = sort_files

        if not self.lidar_dir.exists():
            raise FileNotFoundError(f"Lidar directory not found: {self.lidar_dir}")

        # Get list of pickle files
        self.lidar_files = self._find_pickle_files()
        if not self.lidar_files:
            raise ValueError(f"No pickle files found in {self.lidar_dir}")

        print(f"Found {len(self.lidar_files)} lidar pickle files")

        # Get RGB files if separate directory
        self.rgb_files: Optional[List[Path]] = None
        if self.rgb_dir and self.rgb_dir.exists():
            self.rgb_files = self._find_image_files()
            print(f"Found {len(self.rgb_files)} RGB images")

    def _find_pickle_files(self) -> List[Path]:
        """Find all pickle files in lidar directory."""
        # Support both .pkl and .pickle extensions
        files = list(self.lidar_dir.glob("*.pkl"))
        files.extend(self.lidar_dir.glob("*.pickle"))
        # Remove duplicates (in case both patterns match somehow)
        files = list(set(files))
        if self.sort_files:
            files.sort()
        return files

    def _find_image_files(self) -> List[Path]:
        """Find all image files in RGB directory."""
        if not self.rgb_dir:
            return []

        # Support multiple image formats
        patterns = ["*.png", "*.jpg", "*.jpeg", "*.pkl"]
        files = []
        for pattern in patterns:
            files.extend(self.rgb_dir.glob(pattern))

        if self.sort_files:
            files.sort()
        return files

    def _load_pickle(self, file_path: Path) -> tuple:
        """
        Load data from pickle file.
        
        Returns:
            Tuple of (timestamp, data_dict) or just data_dict if not a tuple
        """
        with open(file_path, 'rb') as f:
            data = pickle.load(f)
        
        # Handle tuple format: (timestamp, data_dict)
        if isinstance(data, tuple) and len(data) == 2:
            return data
        # Handle dict format (backward compatibility)
        elif isinstance(data, dict):
            return (data.get('timestamp', 0.0), data)
        else:
            # Fallback: wrap in tuple with default timestamp
            return (0.0, {'data': data})

    def _load_rgb(self, index: int) -> Optional[np.ndarray]:
        """Load RGB image for given index."""
        # Try to get RGB from separate directory
        if self.rgb_files and index < len(self.rgb_files):
            rgb_file = self.rgb_files[index]

            # If RGB is also pickle
            if rgb_file.suffix == '.pkl':
                rgb_data = self._load_pickle(rgb_file)
                if isinstance(rgb_data, dict):
                    return rgb_data.get('rgb')
                elif isinstance(rgb_data, np.ndarray):
                    return rgb_data
            else:
                # Load as image
                import cv2
                bgr = cv2.imread(str(rgb_file))
                if bgr is not None:
                    return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)

        # Create placeholder RGB if not available
        return np.zeros((480, 640, 3), dtype=np.uint8)

    def __iter__(self) -> Iterator[LidarFrame]:
        """
        Iterate over lidar frames.

        Yields:
            LidarFrame objects
        """
        for idx, lidar_file in enumerate(self.lidar_files):
            # Load lidar data - returns (timestamp, data_dict) tuple
            timestamp, lidar_data = self._load_pickle(lidar_file)
            
            # If timestamp is 0.0 and we got it from dict fallback, use index-based timestamp
            if timestamp == 0.0 and isinstance(lidar_data, dict):
                timestamp = lidar_data.get('timestamp', idx * 0.1)  # Default 10 Hz

            # Extract RGB image
            rgb = None
            if isinstance(lidar_data, dict):
                rgb = lidar_data.get('rgb')
                # Check nested 'data' dict if present
                if rgb is None and 'data' in lidar_data:
                    data_dict = lidar_data['data']
                    if isinstance(data_dict, dict):
                        rgb = data_dict.get('rgb')
            
            if rgb is None:
                rgb = self._load_rgb(idx)

            # Extract lidar measurements
            point_cloud = None
            ranges = None
            angles = None

            if self.lidar_type == "3d":
                # 3D lidar: point cloud
                if isinstance(lidar_data, dict):
                    point_cloud = lidar_data.get('point_cloud')
                    if point_cloud is None:
                        # Try alternative keys
                        point_cloud = lidar_data.get('points', lidar_data.get('xyz'))
                    
                    # Check nested 'data' dict (ROS message format)
                    if point_cloud is None and 'data' in lidar_data:
                        data_dict = lidar_data['data']
                        if isinstance(data_dict, dict):
                            # Try direct access
                            if 'point_cloud' in data_dict:
                                point_cloud = data_dict['point_cloud']
                            elif 'points' in data_dict:
                                point_cloud = data_dict['points']
                            elif 'xyz' in data_dict:
                                point_cloud = data_dict['xyz']
                            
                            # Try nested data['data']['points'] (ROS PointCloud2 format)
                            if point_cloud is None and 'data' in data_dict:
                                nested_data = data_dict['data']
                                if isinstance(nested_data, dict):
                                    if 'points' in nested_data:
                                        point_cloud = nested_data['points']
                                    elif 'point_cloud' in nested_data:
                                        point_cloud = nested_data['point_cloud']
                                    elif 'xyz' in nested_data:
                                        point_cloud = nested_data['xyz']
                            
                            # Check if 'data' is the point cloud directly (numpy array)
                            if point_cloud is None:
                                data_val = data_dict.get('data')
                                if isinstance(data_val, np.ndarray) and data_val.ndim == 2 and data_val.shape[1] >= 3:
                                    point_cloud = data_val

                if point_cloud is None:
                    print(f"Warning: No point cloud in {lidar_file}, skipping")
                    continue
                
                # Ensure point_cloud is numpy array
                if not isinstance(point_cloud, np.ndarray):
                    point_cloud = np.array(point_cloud)

            elif self.lidar_type == "2d":
                # 2D lidar: ranges and angles
                if isinstance(lidar_data, dict):
                    ranges = lidar_data.get('ranges')
                    angles = lidar_data.get('angles')
                    # Check nested 'data' dict
                    if ranges is None and 'data' in lidar_data:
                        data_dict = lidar_data['data']
                        if isinstance(data_dict, dict):
                            ranges = data_dict.get('ranges')
                            angles = data_dict.get('angles')

                if ranges is None:
                    print(f"Warning: No ranges in {lidar_file}, skipping")
                    continue

                # Generate angles if not provided
                if angles is None:
                    num_rays = len(ranges)
                    # Assume 270-degree scan centered forward
                    angles = np.linspace(-np.pi * 0.75, np.pi * 0.75, num_rays)

            # Get frame index
            frame_index = idx
            if isinstance(lidar_data, dict):
                frame_index = lidar_data.get('frame_index', idx)

            yield LidarFrame(
                index=frame_index,
                timestamp_s=timestamp,
                rgb=rgb,
                point_cloud=point_cloud,
                ranges=ranges,
                angles=angles
            )

    def open(self):
        """Open the data source (no-op for pickle files)."""
        pass

    def close(self):
        """Close the data source (no-op for pickle files)."""
        pass

    def __len__(self) -> int:
        """Get number of frames."""
        return len(self.lidar_files)


class CombinedPickleReader:
    """
    Reads synchronized lidar and RGB data from pickle files.

    Expected directory structure:
      data_dir/
        lidar/
          00000.pkl
          00001.pkl
          ...
        rgb/ (or images/)
          00000.pkl (or .png, .jpg)
          00001.pkl
          ...
    """

    def __init__(
        self,
        data_dir: str,
        lidar_subdir: str = "lidar",
        rgb_subdir: str = "rgb",
        lidar_type: str = "3d"
    ):
        """
        Initialize combined pickle reader.

        Args:
            data_dir: Base directory containing lidar and rgb subdirectories,
                     or direct path to lidar directory containing pickle files
            lidar_subdir: Name of lidar subdirectory (default: "lidar")
            rgb_subdir: Name of RGB subdirectory (default: "rgb")
            lidar_type: "3d" or "2d"
        """
        self.data_dir = Path(data_dir)
        
        # Check if the provided directory already contains lidar pickle files
        # (i.e., user passed lidar directory directly)
        lidar_files_in_dir = list(self.data_dir.glob("*.pickle"))
        
        if lidar_files_in_dir:
            # Directory contains pickle files directly - use it as lidar_dir
            self.lidar_dir = self.data_dir
            # Look for RGB in parent directory
            self.rgb_dir = self.data_dir.parent / rgb_subdir
            if not self.rgb_dir.exists():
                # Try alternative names in parent
                for alt_name in ["images", "camera", "color", "video"]:
                    alt_dir = self.data_dir.parent / alt_name
                    if alt_dir.exists():
                        self.rgb_dir = alt_dir
                        break
        else:
            # Assume it's a base directory with subdirectories
            self.lidar_dir = self.data_dir / lidar_subdir
            self.rgb_dir = self.data_dir / rgb_subdir
            
            # Try alternative names if default doesn't exist
            if not self.rgb_dir.exists():
                for alt_name in ["images", "camera", "color", "video"]:
                    alt_dir = self.data_dir / alt_name
                    if alt_dir.exists():
                        self.rgb_dir = alt_dir
                        break

        # Create reader
        self.reader = LidarPickleReader(
            lidar_dir=str(self.lidar_dir),
            rgb_dir=str(self.rgb_dir) if self.rgb_dir.exists() else None,
            lidar_type=lidar_type
        )

    def __iter__(self) -> Iterator[LidarFrame]:
        """Iterate over frames."""
        return iter(self.reader)

    def open(self):
        """Open the data source."""
        self.reader.open()

    def close(self):
        """Close the data source."""
        self.reader.close()

    def __len__(self) -> int:
        """Get number of frames."""
        return len(self.reader)


# ========== Example Usage ==========

def process_pickle_directory(
    data_dir: str,
    db_path: str = "./lidar_graph.db",
    lidar_type: str = "3d",
    max_frames: Optional[int] = None
):
    """
    Process lidar pickle files from a directory.

    Args:
        data_dir: Directory like "unitree_office_walk" containing lidar/ subdirectory
        db_path: Path to save database
        lidar_type: "3d" for point clouds, "2d" for planar scans
        max_frames: Maximum number of frames to process
    """
    from lidar_adapter import LidarDepthCamera
    from entity_detector import EntityDetector
    from entity_graph import EntityGraph
    from localizer import Localizer

    # Create data source from pickle files
    data_source = CombinedPickleReader(
        data_dir=data_dir,
        lidar_type=lidar_type
    )

    print(f"Processing {len(data_source)} frames from {data_dir}")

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
        lidar_type=lidar_type
    )

    # Create VLM query function (you need to implement this)
    # from example_usage import example_vlm_query_claude
    # vlm_fn = example_vlm_query_claude
    vlm_fn = None  # Set to None to skip entity detection (just build depth maps)

    # Initialize components
    entity_graph = EntityGraph(db_path=db_path)
    entity_detector = EntityDetector(vlm_query_fn=vlm_fn)
    localizer = Localizer(entity_graph, entity_detector)

    # Process frames
    with lidar_camera:
        for i, depth_frame in enumerate(lidar_camera.frames()):
            if max_frames and i >= max_frames:
                break

            print(f"\n--- Frame {i}/{len(data_source)} @ {depth_frame.timestamp_s:.2f}s ---")

            if vlm_fn is not None:
                # Detect entities with VLM
                entities = entity_detector.detect(
                    depth_frame.rgb,
                    depth_frame.depth,
                    camera_intrinsics={
                        "fx": 525.0, "fy": 525.0,
                        "cx": 320.0, "cy": 240.0
                    }
                )

                print(f"Detected {len(entities)} entities")

                # Get relations from detector
                relations = entity_detector.get_latest_relations()
                print(f"Found {len(relations)} relations")

                # Update graph with entities and relations
                entity_graph.update_from_frame(
                    entities,
                    robot_position=None,
                    timestamp=depth_frame.timestamp_s,
                    relations=relations
                )

                # Estimate distances with VLM (if we have 2+ entities)
                if len(entities) >= 2:
                    print("Estimating distances with VLM...")
                    entity_graph.estimate_distances_with_vlm(
                        depth_frame.rgb,
                        vlm_fn,
                        timestamp=depth_frame.timestamp_s,
                        max_pairs=min(5, len(entities) * (len(entities) - 1) // 2)
                    )

                # Localize
                position, matched = localizer.localize(entities)
                if position is not None:
                    print(f"Position: {position}")
                    print(f"Matched entities: {matched}")
            else:
                print("Skipping entity detection (no VLM function provided)")
                print(f"Depth map shape: {depth_frame.depth.shape}")
                print(f"Depth range: {depth_frame.depth.min():.2f}m - {depth_frame.depth.max():.2f}m")
                
                # Example: Query distance from depth map (unrelated to DB)
                # from depth_map_queries import get_distance_at_pixel
                # center_distance = get_distance_at_pixel(
                #     depth_frame.depth, 
                #     pixel_x=320, 
                #     pixel_y=240
                # )
                # print(f"Distance at center pixel: {center_distance:.2f}m")

    # Save database
    entity_graph.save()
    entity_graph.close()

    print(f"\n=== Processing complete ===")
    if entity_graph.db:
        stats = entity_graph.db.get_stats()
        print(f"Database saved to: {db_path}")
        print(f"Total entities: {stats['entities']}")
        print(f"Total distances: {stats['distances']}")


if __name__ == "__main__":
    import sys

    if len(sys.argv) < 2:
        print("Usage:")
        print("  python lidar_pickle_reader.py <data_dir> [lidar_type] [max_frames] [db_path]")
        print()
        print("Example:")
        print("  python lidar_pickle_reader.py unitree_office_walk 3d 100")
        print("  python lidar_pickle_reader.py unitree_office_walk 2d")
        sys.exit(1)

    data_dir = sys.argv[1]
    lidar_type = sys.argv[2] if len(sys.argv) > 2 else "3d"
    max_frames = int(sys.argv[3]) if len(sys.argv) > 3 else None
    db_path = sys.argv[4] if len(sys.argv) > 4 else "./lidar_graph.db"

    process_pickle_directory(data_dir, db_path, lidar_type, max_frames)
