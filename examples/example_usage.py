"""
Example usage of the entity graph localization system with video files.

This shows how to:
1. Set up a VLM query function
2. Process a video file
3. Use the persisted database
"""

import numpy as np
from main import EntityGraphLocalizationSystem


def example_vlm_query_claude(image: np.ndarray, prompt: str) -> str:
    """
    Example VLM query function using Claude.

    To use this, install: pip install anthropic pillow
    And set your API key: export ANTHROPIC_API_KEY=your-key-here
    """
    import anthropic
    import base64
    from PIL import Image
    import io
    import os

    api_key = os.environ.get("ANTHROPIC_API_KEY")
    if not api_key:
        raise ValueError("ANTHROPIC_API_KEY environment variable not set")

    client = anthropic.Anthropic(api_key=api_key)

    # Convert numpy array to base64
    pil_image = Image.fromarray(image)
    buffer = io.BytesIO()
    pil_image.save(buffer, format="PNG")
    image_data = base64.b64encode(buffer.getvalue()).decode()

    # Query Claude
    message = client.messages.create(
        model="claude-3-5-sonnet-20241022",
        max_tokens=4096,
        messages=[{
            "role": "user",
            "content": [
                {
                    "type": "image",
                    "source": {
                        "type": "base64",
                        "media_type": "image/png",
                        "data": image_data
                    }
                },
                {"type": "text", "text": prompt}
            ]
        }]
    )

    return message.content[0].text


def example_vlm_query_openai(image: np.ndarray, prompt: str) -> str:
    """
    Example VLM query function using GPT-4V.

    To use this, install: pip install openai pillow
    And set your API key: export OPENAI_API_KEY=your-key-here
    """
    import openai
    import base64
    from PIL import Image
    import io
    import os

    api_key = os.environ.get("OPENAI_API_KEY")
    if not api_key:
        raise ValueError("OPENAI_API_KEY environment variable not set")

    client = openai.OpenAI(api_key=api_key)

    # Convert numpy array to base64
    pil_image = Image.fromarray(image)
    buffer = io.BytesIO()
    pil_image.save(buffer, format="PNG")
    image_data = base64.b64encode(buffer.getvalue()).decode()

    # Query GPT-4V
    response = client.chat.completions.create(
        model="gpt-4o",
        messages=[{
            "role": "user",
            "content": [
                {"type": "text", "text": prompt},
                {
                    "type": "image_url",
                    "image_url": {
                        "url": f"data:image/png;base64,{image_data}"
                    }
                }
            ]
        }],
        max_tokens=4096
    )

    return response.choices[0].message.content


def process_video_file(video_path: str, db_path: str = "./entity_graph.db", max_frames: int = None):
    """
    Process a video file and build entity graph.

    Args:
        video_path: Path to .mp4 or other video file
        db_path: Path where database will be saved
        max_frames: Maximum number of frames to process (None for all)
    """
    # Choose your VLM function (uncomment one)
    vlm_fn = example_vlm_query_claude  # Using Claude
    # vlm_fn = example_vlm_query_openai  # Or use GPT-4V

    # Initialize system
    system = EntityGraphLocalizationSystem(
        camera_source=video_path,
        vlm_query_fn=vlm_fn,
        db_path=db_path,
        use_odometry=False
    )

    # Process video
    try:
        print(f"Processing video: {video_path}")
        print(f"Database will be saved to: {db_path}")
        system.run(max_frames=max_frames)
    except KeyboardInterrupt:
        print("\nStopped by user")
    finally:
        system.close()

    # Print statistics
    if system.entity_graph.db:
        stats = system.entity_graph.db.get_stats()
        print(f"\n=== Final Statistics ===")
        print(f"Total entities: {stats['entities']}")
        print(f"Total distances: {stats['distances']}")
        print(f"Total relations: {stats['relations']}")

        # Show some entities
        entities = system.entity_graph.db.get_all_entities()
        print(f"\n=== Detected Entities ===")
        for entity in entities[:10]:  # Show first 10
            print(f"  {entity['entity_id']}: {entity['descriptor']} ({entity['entity_type']})")


def query_existing_database(db_path: str = "./entity_graph.db"):
    """
    Query an existing database to see what was learned.

    Args:
        db_path: Path to existing database
    """
    from entity_graph_db import EntityGraphDB

    db = EntityGraphDB(db_path)

    # Get statistics
    stats = db.get_stats()
    print(f"=== Database Statistics ===")
    print(f"Total entities: {stats['entities']}")
    print(f"Total distances: {stats['distances']}")
    print(f"Total relations: {stats['relations']}")

    # Get all entities
    entities = db.get_all_entities()
    print(f"\n=== All Entities ===")
    for entity in entities:
        print(f"  {entity['entity_id']}: {entity['descriptor']} ({entity['entity_type']})")

    # For each entity, show nearby entities
    print(f"\n=== Spatial Relationships ===")
    for entity in entities[:5]:  # Show first 5
        nearby = db.get_nearby_entities(entity['entity_id'], max_distance=5.0)
        if nearby:
            print(f"\nNear {entity['entity_id']} ({entity['descriptor']}):")
            for neighbor in nearby:
                print(f"  - {neighbor['entity_id']} ({neighbor['descriptor']}): "
                      f"{neighbor['distance_meters']:.2f}m ({neighbor['distance_category']})")

    db.close()


if __name__ == "__main__":
    import sys

    if len(sys.argv) < 2:
        print("Usage:")
        print("  Process video:  python example_usage.py video.mp4 [db_path] [max_frames]")
        print("  Query database: python example_usage.py --query [db_path]")
        sys.exit(1)

    if sys.argv[1] == "--query":
        db_path = sys.argv[2] if len(sys.argv) > 2 else "./entity_graph.db"
        query_existing_database(db_path)
    else:
        video_path = sys.argv[1]
        db_path = sys.argv[2] if len(sys.argv) > 2 else "./entity_graph.db"
        max_frames = int(sys.argv[3]) if len(sys.argv) > 3 else None

        process_video_file(video_path, db_path, max_frames)
