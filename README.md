# Semantic Localization using Entity Graphs

Localization system using semantic entities (walls, doors, furniture) as landmarks. Builds entity graphs with stability weighting, geometric consistency, and graph signatures for robust place recognition.

- VLM-based entity detection with CLIP embeddings
- Stability-weighted localization (walls > furniture > objects > people)
- Geometric consistency validation for entity matching
- Graph signatures for place recognition
- Distance-based triangulation
- SQLite persistence with 3 graph types (relations, distances, semantic)

```
detection/          # Entity detection and matching
  entity_detector.py
  entity_deduplicator.py

depth/              # Depth processing
  depth_camera.py
  lidar_adapter.py
  lidar_pickle_reader.py

graph/              # Entity graph storage
  entity_graph.py
  entity_graph_db.py
  entity_stability.py

localization/       # Localization algorithms
  localizer.py
  navigation.py
  odometry.py

utils/              # VLM prompts and parsers
  prompts.py
  parsers.py
  helpers.py
```

## Quick Start

```bash
# Generate entity graph from lidar data
python test_generate_db.py unitree_office_walk 50

# Run localization from video
python main.py --video path/to/video.mp4 --db entity_graph.db

# Visualize graph
python graph_viz_server.py entity_graph.db
```

See ARCHITECTURE.txt for detailed design decisions, algorithms, and trade-offs.
