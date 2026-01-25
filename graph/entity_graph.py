"""
Entity graph for storing entities and their spatial relationships.

Classes:
- Edge: Relationship between two entities
- EntityGraph: In-memory graph with SQLite persistence

Key Methods:
- update_from_frame(): Add entities, relations, and compute distances
- add_entity(): Add or update entity in graph
- save(): Persist to database

Database Integration:
- Automatic distance computation from 3D positions
- Relation storage from VLM
- CLIP embedding persistence
"""

from dataclasses import dataclass
from typing import Dict, List, Optional, Set, Tuple

import numpy as np

from detection.entity_detector import Entity
from graph.entity_graph_db import EntityGraphDB


@dataclass
class Edge:
    """Edge in entity graph representing relationship between two entities."""
    entity1_id: str
    entity2_id: str
    distance: float  # Distance in meters
    confidence: float = 1.0  # Confidence in the relationship
    timestamp: float = 0.0  # When this relationship was observed


class EntityGraph:
    """
    Graph structure for entities and their spatial relationships.

    Nodes: Entities (objects detected in the environment)
    Edges: Distances/relationships between entities

    Can optionally persist to EntityGraphDB for advanced querying and persistence.
    """

    def __init__(self, db_path: Optional[str] = None):
        """
        Initialize empty entity graph.

        Args:
            db_path: Optional path to SQLite database for persistence
        """
        self.entities: Dict[str, Entity] = {}  # entity_id -> Entity
        self.edges: Dict[Tuple[str, str], Edge] = {}  # (id1, id2) -> Edge
        self.adjacency: Dict[str, Set[str]] = {}  # entity_id -> set of neighbor IDs

        # Optional database for persistence and advanced queries
        self.db: Optional[EntityGraphDB] = None
        if db_path:
            self.db = EntityGraphDB(db_path)

    def add_entity(
        self, 
        entity: Entity, 
        timestamp: float = 0.0,
        entity_type: Optional[str] = None
    ) -> None:
        """
        Add an entity to the graph.

        Args:
            entity: Entity to add
            timestamp: Timestamp when entity was observed
            entity_type: Optional explicit entity type. If not provided, will be inferred from label.
            Ideally this should come from VLM detection response.
        """
        if entity.id not in self.entities:
            self.entities[entity.id] = entity
            self.adjacency[entity.id] = set()

        # Persist to database if available
        if self.db:
            # Determine entity type: use provided type, check Entity metadata, or infer from label
            if entity_type is None:
                # Check if entity has type in metadata (if Entity dataclass supports it)
                entity_type = getattr(entity, 'entity_type', None)
            
            # Infer from label if still not available
            entity_type = self._infer_entity_type(entity.label, entity_type_hint=entity_type)
            
            # Build metadata including CLIP embedding if available
            metadata = {
                "confidence": entity.confidence,
                "bbox": entity.bbox.tolist() if entity.bbox is not None else None,
                "center_3d": entity.center_3d.tolist() if entity.center_3d is not None else None,
            }
            
            # Add CLIP embedding if available
            clip_emb = getattr(entity, 'clip_embedding', None)
            if clip_emb is not None:
                metadata["clip_embedding"] = clip_emb.tolist()
            
            self.db.upsert_entity(
                entity_id=entity.id,
                entity_type=entity_type,
                descriptor=entity.label,
                timestamp_s=timestamp,
                metadata=metadata,
            )

    def _infer_entity_type(self, label: str, entity_type_hint: Optional[str] = None) -> str:
        """
        Infer entity type from label or use provided hint.
        
        This is a fallback method - ideally entity types should come from:
        1. VLM detection response (if entity_type is provided in detection)
        2. Explicit entity_type parameter when adding entities
        3. This fallback inference (simple keyword matching)
        """
        # If explicit type provided, use it
        if entity_type_hint:
            return entity_type_hint
        
        # Simple keyword-based inference as fallback
        label_lower = label.lower()
        
        if any(word in label_lower for word in ["person", "man", "woman", "child", "human", "people"]):
            return "person"
        elif any(word in label_lower for word in ["screen", "monitor", "display", "tv", "laptop", "computer"]):
            return "screen"
        elif any(word in label_lower for word in ["door", "wall", "room", "kitchen", "bedroom", "office", "hallway", "corridor"]):
            return "location"
        elif any(word in label_lower for word in ["text", "sign", "label", "writing", "poster", "board"]):
            return "text"
        elif any(word in label_lower for word in ["chair", "table", "desk", "sofa", "couch", "furniture"]):
            return "furniture"
        else:
            return "object"

    def add_edge(
        self,
        entity1_id: str,
        entity2_id: str,
        distance: float,
        confidence: float = 1.0,
        timestamp: float = 0.0
    ) -> None:
        """
        Add an edge between two entities.

        Args:
            entity1_id: ID of first entity
            entity2_id: ID of second entity
            distance: Distance between entities in meters
            confidence: Confidence in the measurement
            timestamp: When this relationship was observed
        """
        # Ensure entities exist
        if entity1_id not in self.entities:
            raise ValueError(f"Entity {entity1_id} not in graph")
        if entity2_id not in self.entities:
            raise ValueError(f"Entity {entity2_id} not in graph")

        # Create edge (undirected, so store both directions)
        edge = Edge(entity1_id, entity2_id, distance, confidence, timestamp)
        key1 = (entity1_id, entity2_id)
        key2 = (entity2_id, entity1_id)

        # Update if edge exists (keep best confidence or average distance)
        if key1 in self.edges:
            existing = self.edges[key1]
            # Update with better confidence or average distance
            if confidence > existing.confidence:
                self.edges[key1] = edge
                self.edges[key2] = edge
            else:
                # Average the distance
                existing.distance = (existing.distance + distance) / 2.0
        else:
            self.edges[key1] = edge
            self.edges[key2] = edge

        # Update adjacency
        self.adjacency[entity1_id].add(entity2_id)
        self.adjacency[entity2_id].add(entity1_id)

        # Persist to database if available
        if self.db:
            # Categorize distance
            if distance < 1.0:
                category = "near"
            elif distance < 3.0:
                category = "medium"
            else:
                category = "far"

            self.db.add_distance(
                entity_a_id=entity1_id,
                entity_b_id=entity2_id,
                distance_meters=distance,
                distance_category=category,
                confidence=confidence,
                timestamp_s=timestamp,
                method="depth_estimation",
            )

    def compute_distance_from_robot(
        self, 
        entity1: Entity, 
        entity2: Entity,
        robot_position: Optional[np.ndarray] = None
    ) -> float:
        """
        Compute distance between two entities.
        
        If both entities have 3D positions, compute directly.
        Otherwise, use robot position as reference.
        
        Args:
            entity1: First entity
            entity2: Second entity
            robot_position: Optional robot 3D position [x, y, z]
            
        Returns:
            Distance in meters
        """
        if entity1.center_3d is not None and entity2.center_3d is not None:
            # Direct 3D distance
            return np.linalg.norm(entity1.center_3d - entity2.center_3d)
        
        if robot_position is not None:
            # Use robot as reference point
            # If we have robot position, we can estimate distance
            # This is a simplified calculation - in practice, you'd use
            # the depth camera measurements more carefully
            if entity1.center_3d is not None:
                dist1 = np.linalg.norm(entity1.center_3d - robot_position)
            else:
                dist1 = 0.0
                
            if entity2.center_3d is not None:
                dist2 = np.linalg.norm(entity2.center_3d - robot_position)
            else:
                dist2 = 0.0
            
            # Estimate distance using law of cosines if we have angles
            # For now, return difference as approximation
            return abs(dist1 - dist2)
        
        # Fallback: return 0 if we can't compute
        return 0.0

    def update_from_frame(
        self,
        entities: List[Entity],
        robot_position: Optional[np.ndarray] = None,
        timestamp: float = 0.0,
        relations: Optional[List[dict]] = None
    ) -> None:
        """
        Update graph with entities detected in a new frame.

        Adds entities and computes distances between all pairs of entities
        visible in the same frame.

        Args:
            entities: List of entities detected in current frame
            robot_position: Optional robot 3D position
            timestamp: Timestamp of the frame
            relations: Optional list of relations from VLM detection
        """
        # Add all entities
        for entity in entities:
            self.add_entity(entity, timestamp=timestamp)

        # Add edges between all pairs of entities in this frame
        for i, entity1 in enumerate(entities):
            for entity2 in entities[i+1:]:
                distance = self.compute_distance_from_robot(
                    entity1, entity2, robot_position
                )
                if distance > 0:  # Only add if we have a valid distance
                    self.add_edge(
                        entity1.id,
                        entity2.id,
                        distance,
                        timestamp=timestamp
                    )

        # Save relations to database if provided
        if relations and self.db:
            for relation in relations:
                subject_id = relation.get("subject")
                object_id = relation.get("object")
                relation_type = relation.get("type")
                confidence = relation.get("confidence", 1.0)
                evidence = relation.get("evidence", [])
                notes = relation.get("notes", "")

                # Only save if both entities exist
                if subject_id in self.entities and object_id in self.entities:
                    self.db.add_relation(
                        relation_type=relation_type,
                        subject_id=subject_id,
                        object_id=object_id,
                        confidence=confidence,
                        timestamp_s=timestamp,
                        evidence=evidence,
                        notes=notes
                    )

    def get_neighbors(self, entity_id: str) -> List[str]:
        """Get neighbor entity IDs for a given entity."""
        return list(self.adjacency.get(entity_id, set()))

    def get_path(
        self, 
        start_id: str, 
        end_id: str,
        max_depth: int = 10
    ) -> Optional[List[str]]:
        """
        Find shortest path between two entities using BFS.
        
        Args:
            start_id: Starting entity ID
            end_id: Target entity ID
            max_depth: Maximum search depth
            
        Returns:
            List of entity IDs forming the path, or None if no path found
        """
        if start_id == end_id:
            return [start_id]

        if start_id not in self.entities or end_id not in self.entities:
            return None

        # BFS to find shortest path
        queue = [(start_id, [start_id])]
        visited = {start_id}
        depth = 0

        while queue and depth < max_depth:
            next_level = []
            for current_id, path in queue:
                neighbors = self.get_neighbors(current_id)
                for neighbor_id in neighbors:
                    if neighbor_id == end_id:
                        return path + [neighbor_id]
                    if neighbor_id not in visited:
                        visited.add(neighbor_id)
                        next_level.append((neighbor_id, path + [neighbor_id]))
            queue = next_level
            depth += 1

        return None

    def get_entities_in_range(
        self, 
        entity_id: str, 
        max_distance: float
    ) -> List[Tuple[str, float]]:
        """
        Get all entities within a certain distance of a given entity.
        
        Args:
            entity_id: Reference entity ID
            max_distance: Maximum distance threshold
            
        Returns:
            List of (entity_id, distance) tuples
        """
        if entity_id not in self.entities:
            return []

        # BFS to find all entities within range
        queue = [(entity_id, 0.0)]
        visited = {entity_id}
        results = []

        while queue:
            current_id, current_dist = queue.pop(0)
            
            if current_id != entity_id and current_dist <= max_distance:
                results.append((current_id, current_dist))

            neighbors = self.get_neighbors(current_id)
            for neighbor_id in neighbors:
                if neighbor_id not in visited:
                    edge_key = (current_id, neighbor_id)
                    if edge_key in self.edges:
                        edge = self.edges[edge_key]
                        new_dist = current_dist + edge.distance
                        if new_dist <= max_distance:
                            visited.add(neighbor_id)
                            queue.append((neighbor_id, new_dist))

        return results

    def get_entity_roster(self) -> list[dict[str, str]]:
        """
        Get entity roster for VLM prompts.

        Returns:
            List of dicts with 'id' and 'descriptor' keys
        """
        if self.db:
            entities = self.db.get_all_entities()
            return [
                {"id": e["entity_id"], "descriptor": e["descriptor"]}
                for e in entities
            ]
        else:
            return [
                {"id": entity.id, "descriptor": entity.label}
                for entity in self.entities.values()
            ]

    def estimate_distances_with_vlm(
        self,
        image: np.ndarray,
        vlm_query_fn,
        timestamp: float = 0.0,
        max_pairs: int = 5
    ) -> None:
        """
        Use VLM to estimate distances between entities and update graph.

        Args:
            image: RGB image containing the entities
            vlm_query_fn: Function that takes (image, prompt) and returns VLM response
            timestamp: Timestamp for the measurements
            max_pairs: Maximum number of entity pairs to estimate
        """
        if not self.db:
            return

        from prompts import build_batch_distance_estimation_prompt
        from parsers import parse_batch_distance_response

        # Get entities that need distance estimates
        entities = list(self.entities.values())
        if len(entities) < 2:
            return

        # Build pairs that don't have distances yet
        pairs = []
        for i, entity1 in enumerate(entities):
            for entity2 in entities[i+1:]:
                # Check if we already have a distance
                existing = self.db.get_distance(entity1.id, entity2.id)
                if not existing:
                    pairs.append(
                        (
                            {"id": entity1.id, "descriptor": entity1.label},
                            {"id": entity2.id, "descriptor": entity2.label},
                        )
                    )
                if len(pairs) >= max_pairs:
                    break
            if len(pairs) >= max_pairs:
                break

        if not pairs:
            return

        # Query VLM
        prompt = build_batch_distance_estimation_prompt(pairs)
        response = vlm_query_fn(image, prompt)
        results = parse_batch_distance_response(response, pairs)

        # Add distances to graph
        for result in results:
            if result["category"] in ("near", "medium", "far") and result["distance_m"]:
                self.add_edge(
                    result["entity_a_id"],
                    result["entity_b_id"],
                    result["distance_m"],
                    confidence=result["confidence"],
                    timestamp=timestamp,
                )

    def save(self) -> None:
        """Commit changes to database if available."""
        if self.db:
            self.db.commit()

    def close(self) -> None:
        """Close database connection if available."""
        if self.db:
            self.db.close()

