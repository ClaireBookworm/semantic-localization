"""
Generate entity graph database from lidar pickle data.

Usage:
    python test_generate_db.py [data_dir] [max_frames]

Examples:
    python test_generate_db.py unitree_office_walk
    python test_generate_db.py unitree_office_walk 100
    python test_generate_db.py other_dataset 50

Database will be saved to: {data_dir}/entity_graph.db
"""

import sys
from pathlib import Path
import os
import numpy as np
import base64
import io

# Add current directory to path
sys.path.insert(0, str(Path(__file__).parent))

# Load environment variables
try:
    from dotenv import load_dotenv
    load_dotenv()
except ImportError:
    print("Warning: python-dotenv not installed. Install with: pip install python-dotenv")

openai_api_key = os.getenv("OPENAI_API_KEY")


def vlm_query_openai_gpt4o_mini(image: np.ndarray, prompt: str) -> str:
    """
    VLM query function using GPT-4o-mini.
    
    Args:
        image: RGB image array (H, W, 3) uint8
        prompt: Text prompt for the VLM
        
    Returns:
        VLM response text
    """
    try:
        import openai
    except ImportError:
        raise ImportError("openai package not installed. Run: pip install openai")
    
    try:
        from PIL import Image
    except ImportError:
        raise ImportError("pillow package not installed. Run: pip install pillow")
    
    if not openai_api_key:
        raise ValueError("OPENAI_API_KEY not found in environment. Check your .env file.")
    
    client = openai.OpenAI(api_key=openai_api_key)
    
    # Convert numpy array to PIL Image
    if isinstance(image, np.ndarray):
        # Ensure it's uint8 and in correct format
        if image.dtype != np.uint8:
            image = (image * 255).astype(np.uint8) if image.max() <= 1.0 else image.astype(np.uint8)
        
        # Convert RGB to PIL Image
        pil_image = Image.fromarray(image)
    else:
        pil_image = image
    
    # Convert PIL Image to base64
    buffered = io.BytesIO()
    pil_image.save(buffered, format="PNG")
    img_base64 = base64.b64encode(buffered.getvalue()).decode("utf-8")
    
    # Query GPT-4o-mini
    response = client.chat.completions.create(
        model="gpt-4o-mini",
        messages=[
            {
                "role": "user",
                "content": [
                    {
                        "type": "text",
                        "text": prompt
                    },
                    {
                        "type": "image_url",
                        "image_url": {
                            "url": f"data:image/png;base64,{img_base64}"
                        }
                    }
                ]
            }
        ],
        max_tokens=1000
    )
    
    return response.choices[0].message.content


def main():
    """Generate entity graph database from lidar pickle data."""
    # Accept folder name from command line
    if len(sys.argv) > 1:
        data_dir = sys.argv[1]
    else:
        data_dir = "unitree_office_walk"

    # Database goes in the data directory
    db_path = f"{data_dir}/entity_graph.db"
    lidar_type = "3d"
    max_frames = int(sys.argv[2]) if len(sys.argv) > 2 else 50
    
    print("=" * 60)
    print("Generating Entity Graph Database")
    print("=" * 60)
    print(f"Data directory: {data_dir}")
    print(f"Database path: {db_path}")
    print(f"Lidar type: {lidar_type}")
    print(f"Max frames: {max_frames}")
    print()
    
    # Set up VLM function for entity detection
    vlm_fn = None
    if openai_api_key:
        print("✅ OpenAI API key found - enabling entity detection with GPT-4o-mini")
        vlm_fn = vlm_query_openai_gpt4o_mini
    else:
        print("⚠️  No OpenAI API key found - entity detection will be skipped")
        print("   Add OPENAI_API_KEY to your .env file to enable entity detection")
    
    # We need to modify process_pickle_directory to accept vlm_fn
    # For now, let's create a wrapper that passes vlm_fn
    try:
        # Import the function and modify it inline, or create a custom version
        from depth.lidar_pickle_reader import CombinedPickleReader
        from depth.lidar_adapter import LidarDepthCamera
        from detection.entity_detector import EntityDetector
        from graph.entity_graph import EntityGraph
        from localization.localizer import Localizer
        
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
        
        # Initialize components
        entity_graph = EntityGraph(db_path=db_path)
        entity_detector = EntityDetector(vlm_query_fn=vlm_fn)
        
        # Load existing embeddings from database for faster matching
        if entity_graph.db and entity_detector.deduplicator:
            entity_detector.load_embeddings_from_db(entity_graph.db)
        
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

                    # Get relations from VLM
                    relations = entity_detector.get_latest_relations()
                    print(f"Found {len(relations)} relations")

                    # Update graph with entities and relations
                    entity_graph.update_from_frame(
                        entities,
                        robot_position=None,
                        timestamp=depth_frame.timestamp_s,
                        relations=relations
                    )

                    # Distances are automatically computed from lidar depth data
                    # in update_from_frame() based on entities' center_3d positions

                    # Localize
                    position, matched = localizer.localize(entities)
                    if position is not None:
                        print(f"Position: {position}")
                        print(f"Matched entities: {matched}")
                else:
                    print("Skipping entity detection (no VLM function provided)")
                    print(f"Depth map shape: {depth_frame.depth.shape}")
                    print(f"Depth range: {depth_frame.depth.min():.2f}m - {depth_frame.depth.max():.2f}m")
        
        # Save database
        entity_graph.save()
        entity_graph.close()
        
        print()
        print("=" * 60)
        print("✅ Database generation complete!")
        print("=" * 60)
        print(f"Database saved to: {db_path}")

        # Show final statistics
        if entity_graph.db:
            stats = entity_graph.db.get_stats()
            print()
            print("Database Statistics:")
            print(f"  Entities: {stats['entities']}")
            print(f"  Relations: {stats['relations']}")
            print(f"  Distances: {stats['distances']}")
            print(f"  Semantic Relations: {stats['semantic_relations']}")

        print()
        print("To visualize the graph, run:")
        print(f"  python graph_viz_server.py {db_path}")
        print()
        
    except Exception as e:
        print(f"❌ Error: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)


if __name__ == "__main__":
    main()

