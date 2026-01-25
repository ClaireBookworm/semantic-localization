"""
Main entry point for entity graph localization system.

Pipeline:
1. Read depth frames (RGB + depth)
2. Detect entities using VLM
3. Compute 3D positions from depth
4. Localize against entity graph
5. Update graph with new entities/relations
6. Optional: Navigate to goal entities

System Architecture:
- DepthCamera: Frame acquisition
- EntityDetector: VLM-based detection
- EntityGraph: Persistent graph storage
- Localizer: Stability-weighted localization
- Navigator: Graph-based path planning
"""

import argparse
import time
from typing import Callable, Optional

import numpy as np

from depth.depth_camera import DepthCamera, DepthFrame
from detection.entity_detector import EntityDetector
from graph.entity_graph import EntityGraph
from localization.localizer import Localizer
from localization.navigation import Navigator
from localization.odometry import Odometry


class EntityGraphLocalizationSystem:
    """
    Main system for entity graph-based localization.
    
    Integrates:
    - Depth camera for RGB + depth data
    - Entity detection
    - Entity graph construction
    - Localization
    - Navigation
    - Optional odometry
    """

    def __init__(
        self,
        camera_source: int | str = 0,
        vlm_query_fn: Optional[Callable] = None,
        db_path: str = "./entity_graph.db",
        use_odometry: bool = False
    ):
        """
        Initialize the localization system.

        Args:
            camera_source: Depth camera source (index or video file path)
            vlm_query_fn: Function that takes (image, prompt) and returns VLM response
            db_path: Path to SQLite database for persistence
            use_odometry: Whether to use odometry for fusion
        """
        # Initialize components
        self.depth_camera = DepthCamera(camera_source)
        self.entity_detector = EntityDetector(vlm_query_fn=vlm_query_fn)
        self.entity_graph = EntityGraph(db_path=db_path)
        
        # Load existing embeddings from database for faster matching
        if self.entity_graph.db and self.entity_detector.deduplicator:
            self.entity_detector.load_embeddings_from_db(self.entity_graph.db)
        
        self.localizer = Localizer(self.entity_graph, self.entity_detector)
        self.navigator = Navigator(self.entity_graph)

        self.use_odometry = use_odometry
        self.odometry = Odometry() if use_odometry else None

        self.robot_position: Optional[np.ndarray] = None
        self.db_path = db_path

        print(f"Initialized with database: {db_path}")
        if vlm_query_fn is None:
            print("WARNING: No VLM query function provided. Entity detection will not work.")
            print("Provide vlm_query_fn to enable VLM-based entity detection.")

    def run(self, max_frames: Optional[int] = None) -> None:
        """
        Run the localization system.

        Args:
            max_frames: Maximum number of frames to process (None for unlimited)
        """
        try:
            with self.depth_camera:
                frame_count = 0

                for depth_frame in self.depth_camera.frames():
                    if max_frames and frame_count >= max_frames:
                        break

                    print(f"\n--- Frame {frame_count} @ {depth_frame.timestamp_s:.2f}s ---")

                    # Process frame
                    self.process_frame(depth_frame)

                    frame_count += 1

                print(f"\nProcessed {frame_count} frames")
        finally:
            # Always save database before exiting
            self.save()

    def save(self) -> None:
        """Save entity graph database."""
        print(f"Saving database to {self.db_path}...")
        self.entity_graph.save()
        stats = self.entity_graph.db.get_stats() if self.entity_graph.db else {}
        print(f"Database saved: {stats.get('entities', 0)} entities, "
              f"{stats.get('distances', 0)} distances")

    def close(self) -> None:
        """Close database connections."""
        self.entity_graph.close()

    def process_frame(self, depth_frame: DepthFrame) -> None:
        """
        Process a single depth frame.
        
        Args:
            depth_frame: Depth frame with RGB and depth data
        """
        # 1. Detect entities in frame
        entities = self.entity_detector.detect(
            depth_frame.rgb, 
            depth_frame.depth
        )
        
        print(f"Detected {len(entities)} entities")
        
        if not entities:
            print("No entities detected, skipping frame")
            return

        # 2. Compute 3D positions for entities using depth data
        for entity in entities:
            if entity.center_3d is None:
                x, y = int(entity.center_pixel[0]), int(entity.center_pixel[1])
                if 0 <= y < depth_frame.depth.shape[0] and 0 <= x < depth_frame.depth.shape[1]:
                    depth_value = depth_frame.depth[y, x]
                    entity.center_3d = self.depth_camera.get_3d_position(
                        x, y, depth_value, depth_frame.camera_intrinsics
                    )

        # 3. Get odometry estimate if available
        odometry_position = None
        if self.use_odometry and self.odometry:
            odometry_position = self.odometry.get_position()

        # 4. Localize using detected entities
        position, matched_entities = self.localizer.localize(
            entities, 
            odometry_position
        )
        
        if position is not None:
            self.robot_position = position
            print(f"Localized at: {position}")
            print(f"Matched {len(matched_entities)} known entities: {matched_entities}")
            
            # Fuse with odometry if available
            if self.use_odometry and self.odometry:
                confidence = self.localizer.get_localization_confidence(matched_entities)
                fused = self.odometry.fuse_with_entity_localization(
                    position, 
                    confidence
                )
                self.robot_position = fused
                print(f"Fused position: {fused}")
        else:
            print("Could not localize (no known entities in frame)")
            if odometry_position is not None:
                print(f"Using odometry estimate: {odometry_position}")
                self.robot_position = odometry_position

        # 5. Update entity graph with new entities and relationships
        relations = self.entity_detector.get_latest_relations()
        self.entity_graph.update_from_frame(
            entities,
            self.robot_position,
            depth_frame.timestamp_s,
            relations=relations
        )

        # 6. Estimate distances with VLM if possible
        if len(entities) >= 2 and self.entity_detector.vlm_query_fn is not None:
            self.entity_graph.estimate_distances_with_vlm(
                depth_frame.rgb,
                self.entity_detector.vlm_query_fn,
                timestamp=depth_frame.timestamp_s,
                max_pairs=min(5, len(entities) * (len(entities) - 1) // 2)
            )

        print(f"Graph now has {len(self.entity_graph.entities)} entities "
              f"and {len(self.entity_graph.edges) // 2} edges")

    def navigate_to_entity(self, goal_entity_id: str) -> Optional[list]:
        """
        Navigate to a specific entity.
        
        Args:
            goal_entity_id: ID of target entity
            
        Returns:
            Path as list of entity IDs, or None if unreachable
        """
        if not self.current_entities:
            print("No current entities visible, cannot determine starting point")
            return None

        # Use first visible entity as starting point
        start_id = self.localizer.current_entities[0]
        
        path = self.navigator.plan_path(start_id, goal_entity_id)
        
        if path:
            distance = self.navigator.get_path_distance(path)
            print(f"Path to {goal_entity_id}: {path}")
            print(f"Total distance: {distance:.2f}m")
        else:
            print(f"No path found to {goal_entity_id}")
        
        return path

    @property
    def current_entities(self) -> list:
        """Get currently visible entity IDs."""
        return self.localizer.current_entities


def create_vlm_query_function():
    """
    Create a VLM query function.

    TODO: Replace this with your actual VLM implementation.
    Options:
    - Claude (Anthropic)
    - GPT-4V (OpenAI)
    - Gemini (Google)
    - Local models (LLaVA, etc.)
    """
    def vlm_query(image: np.ndarray, prompt: str) -> str:
        """
        Query VLM with image and prompt.

        Args:
            image: RGB image array (H, W, 3)
            prompt: Text prompt

        Returns:
            VLM response text
        """
        # TODO: Implement your VLM API call here
        # Example with Claude:
        # import anthropic
        # import base64
        # from PIL import Image
        # import io
        #
        # client = anthropic.Anthropic(api_key="your-key")
        # pil_image = Image.fromarray(image)
        # buffer = io.BytesIO()
        # pil_image.save(buffer, format="PNG")
        # image_data = base64.b64encode(buffer.getvalue()).decode()
        #
        # message = client.messages.create(
        #     model="claude-3-5-sonnet-20241022",
        #     max_tokens=4096,
        #     messages=[{
        #         "role": "user",
        #         "content": [
        #             {"type": "image", "source": {"type": "base64", "media_type": "image/png", "data": image_data}},
        #             {"type": "text", "text": prompt}
        #         ]
        #     }]
        # )
        # return message.content[0].text

        raise NotImplementedError(
            "VLM query function not implemented. "
            "Please implement your VLM API call in create_vlm_query_function()"
        )

    return vlm_query


def main():
    """Main entry point."""
    parser = argparse.ArgumentParser(description="Entity Graph Localization System")
    parser.add_argument(
        "--video",
        type=str,
        default=None,
        help="Path to video file (mp4, avi, etc.) or camera index (0, 1, etc.)"
    )
    parser.add_argument(
        "--db",
        type=str,
        default="./entity_graph.db",
        help="Path to SQLite database file (default: ./entity_graph.db)"
    )
    parser.add_argument(
        "--max-frames",
        type=int,
        default=None,
        help="Maximum number of frames to process (default: all frames)"
    )
    parser.add_argument(
        "--use-odometry",
        action="store_true",
        help="Enable odometry fusion"
    )
    parser.add_argument(
        "--no-vlm",
        action="store_true",
        help="Run without VLM (will skip entity detection)"
    )

    args = parser.parse_args()

    # Determine camera source
    camera_source = args.video if args.video else 0
    if args.video and args.video.isdigit():
        camera_source = int(args.video)

    # Create VLM query function (or None if --no-vlm)
    vlm_fn = None if args.no_vlm else create_vlm_query_function()

    # Initialize system
    system = EntityGraphLocalizationSystem(
        camera_source=camera_source,
        vlm_query_fn=vlm_fn,
        db_path=args.db,
        use_odometry=args.use_odometry
    )

    # Run system
    try:
        print(f"Processing video: {camera_source}")
        print(f"Database: {args.db}")
        print(f"Max frames: {args.max_frames or 'unlimited'}")
        system.run(max_frames=args.max_frames)
    except KeyboardInterrupt:
        print("\nStopped by user")
    except Exception as e:
        print(f"Error: {e}")
        import traceback
        traceback.print_exc()
    finally:
        system.close()

    print("\n=== Final Statistics ===")
    if system.entity_graph.db:
        stats = system.entity_graph.db.get_stats()
        print(f"Total entities: {stats['entities']}")
        print(f"Total distances: {stats['distances']}")
        print(f"Total relations: {stats['relations']}")


if __name__ == "__main__":
    main()

