"""
Localization using entity graph with stability weighting and geometric consistency.

Classes:
- Localizer: Main localization class

Key Methods:
- localize(): Match detected entities to graph, estimate position
- _estimate_position(): Stability-weighted position estimation
- _estimate_position_with_distances(): Triangulation using distance constraints

Features:
- Filters unstable entities (people, moving objects)
- Weights estimates by entity stability scores
- Uses geometric consistency for entity matching
- Supports odometry fusion
"""

from typing import List, Optional, Tuple

import numpy as np

from detection.entity_detector import Entity, EntityDetector
from graph.entity_graph import EntityGraph
from graph.entity_graph_db import EntityGraphDB
from graph.entity_stability import get_stability, is_stable_landmark


class Localizer:
    """
    Localizes robot position using entity graph.
    
    As long as at least one previously seen entity is in frame,
    the robot can determine its location.
    """

    def __init__(self, entity_graph: EntityGraph, entity_detector: EntityDetector):
        """
        Initialize localizer.
        
        Args:
            entity_graph: The entity graph containing known entities
            entity_detector: Entity detector for matching entities
        """
        self.entity_graph = entity_graph
        self.entity_detector = entity_detector
        self.current_position: Optional[np.ndarray] = None  # Robot 3D position
        self.current_entities: List[str] = []  # IDs of entities currently visible

    def localize(
        self, 
        detected_entities: List[Entity],
        robot_odometry: Optional[np.ndarray] = None
    ) -> Tuple[Optional[np.ndarray], List[str]]:
        """
        Localize robot position based on detected entities.
        
        Args:
            detected_entities: Entities detected in current frame
            robot_odometry: Optional odometry estimate for prior
            
        Returns:
            Tuple of (estimated_position, matched_entity_ids)
        """
        matched_entities = []
        
        # Try to match detected entities to known entities
        for detected_entity in detected_entities:
            # Check if this entity exists in graph
            if detected_entity.id in self.entity_graph.entities:
                matched_entities.append(detected_entity.id)
            else:
                # Try to match by features with geometric consistency
                known_entities = list(self.entity_graph.entities.values())
                matched = self.entity_detector.match_entity(
                    detected_entity,
                    known_entities,
                    detected_entities=detected_entities,
                    entity_graph_db=self.entity_graph.db
                )
                if matched:
                    matched_entities.append(matched.id)
                    # Update detected entity ID to match known entity
                    detected_entity.id = matched.id

        self.current_entities = matched_entities

        if not matched_entities:
            # No known entities in frame - cannot localize
            # Could use odometry if available
            if robot_odometry is not None:
                self.current_position = robot_odometry
            return self.current_position, []

        # Estimate position based on matched entities
        position = self._estimate_position(matched_entities, detected_entities, robot_odometry)
        self.current_position = position

        return position, matched_entities

    def _estimate_position(
        self,
        matched_entity_ids: List[str],
        detected_entities: List[Entity],
        robot_odometry: Optional[np.ndarray] = None
    ) -> Optional[np.ndarray]:
        """
        Estimate robot position from matched entities.

        Uses triangulation with distance constraints from the graph database.

        Args:
            matched_entity_ids: IDs of matched entities
            detected_entities: Full list of detected entities (with 3D positions)
            robot_odometry: Optional odometry prior

        Returns:
            Estimated 3D position [x, y, z]
        """
        if not matched_entity_ids:
            return robot_odometry

        # If we have graph DB, use distance-based localization
        if self.entity_graph.db:
            return self._estimate_position_with_distances(
                matched_entity_ids, detected_entities, robot_odometry
            )

        # Fallback to simple position averaging with stability weighting
        entity_positions = []
        weights = []

        for entity_id in matched_entity_ids:
            entity = self.entity_graph.entities.get(entity_id)
            if entity and entity.center_3d is not None:
                # Filter by stability - only use stable landmarks
                entity_type = getattr(entity, "entity_type", "object")
                if not is_stable_landmark(entity_type):
                    continue

                stability_weight = get_stability(entity_type)

                # Find corresponding detected entity for current measurement
                detected = next(
                    (e for e in detected_entities if e.id == entity_id),
                    None
                )

                if detected and detected.center_3d is not None:
                    # Use current measurement
                    entity_positions.append(detected.center_3d)
                    weights.append(stability_weight)
                elif entity.center_3d is not None:
                    # Use graph position with lower weight for older data
                    entity_positions.append(entity.center_3d)
                    weights.append(0.5 * stability_weight)

        if not entity_positions:
            return robot_odometry

        # Weighted average of entity positions
        positions = np.array(entity_positions)
        weights = np.array(weights)
        weights = weights / weights.sum()  # Normalize

        estimated = np.average(positions, axis=0, weights=weights)

        # If we have odometry, fuse with it
        if robot_odometry is not None:
            # Simple weighted average (could use Kalman filter)
            alpha = 0.7  # Trust entity-based estimate more
            estimated = alpha * estimated + (1 - alpha) * robot_odometry

        return estimated

    def _estimate_position_with_distances(
        self,
        matched_entity_ids: List[str],
        detected_entities: List[Entity],
        robot_odometry: Optional[np.ndarray] = None
    ) -> Optional[np.ndarray]:
        """
        Estimate position using distance constraints from graph DB.

        Uses the known distances between entities to triangulate position.

        Args:
            matched_entity_ids: IDs of matched entities
            detected_entities: Detected entities with current measurements
            robot_odometry: Optional odometry prior

        Returns:
            Estimated 3D position
        """
        if not self.entity_graph.db or len(matched_entity_ids) < 2:
            # Need at least 2 matched entities for distance-based localization
            return robot_odometry

        # Filter by stability - only use stable landmarks
        stable_entity_ids = []
        for entity_id in matched_entity_ids:
            entity = self.entity_graph.entities.get(entity_id)
            if entity:
                entity_type = getattr(entity, "entity_type", "object")
                if is_stable_landmark(entity_type):
                    stable_entity_ids.append(entity_id)

        if len(stable_entity_ids) < 2:
            return robot_odometry

        # Get known entity positions from graph
        known_positions = {}
        entity_stabilities = {}
        for entity_id in stable_entity_ids:
            entity = self.entity_graph.entities.get(entity_id)
            if entity and entity.center_3d is not None:
                known_positions[entity_id] = entity.center_3d
                entity_type = getattr(entity, "entity_type", "object")
                entity_stabilities[entity_id] = get_stability(entity_type)

        if len(known_positions) < 2:
            return robot_odometry

        # Get current measurements
        current_measurements = {}
        for detected in detected_entities:
            if detected.id in stable_entity_ids and detected.center_3d is not None:
                current_measurements[detected.id] = detected.center_3d

        if len(current_measurements) < 1:
            return robot_odometry

        # Use the most stable entity as reference
        reference_id = max(
            [eid for eid in stable_entity_ids if eid in known_positions and eid in current_measurements],
            key=lambda eid: entity_stabilities.get(eid, 0.0)
        )

        ref_known_pos = known_positions[reference_id]
        ref_current_pos = current_measurements[reference_id]
        ref_stability = entity_stabilities[reference_id]

        # Simple approach: use the displacement of the reference entity
        # to estimate robot movement
        estimated_position = ref_known_pos - ref_current_pos

        # Refine with other matched entities if available
        other_entities = [eid for eid in stable_entity_ids if eid != reference_id]
        if other_entities:
            positions = [estimated_position]
            weights = [ref_stability]

            for entity_id in other_entities:
                if entity_id in known_positions and entity_id in current_measurements:
                    known_pos = known_positions[entity_id]
                    current_pos = current_measurements[entity_id]

                    # Calculate position estimate from this entity
                    pos_estimate = known_pos - current_pos
                    positions.append(pos_estimate)
                    weights.append(entity_stabilities.get(entity_id, 0.5))

            # Weighted average
            positions = np.array(positions)
            weights = np.array(weights)
            weights = weights / weights.sum()
            estimated_position = np.average(positions, axis=0, weights=weights)

        # Fuse with odometry if available
        if robot_odometry is not None:
            alpha = 0.7
            estimated_position = alpha * estimated_position + (1 - alpha) * robot_odometry

        return estimated_position

    def can_localize(self, detected_entities: List[Entity]) -> bool:
        """
        Check if localization is possible with current frame.
        
        Args:
            detected_entities: Entities detected in current frame
            
        Returns:
            True if at least one known entity is visible
        """
        for entity in detected_entities:
            if entity.id in self.entity_graph.entities:
                return True
            
            # Try matching
            known_entities = list(self.entity_graph.entities.values())
            matched = self.entity_detector.match_entity(entity, known_entities)
            if matched:
                return True
        
        return False

    def get_localization_confidence(self, matched_entity_ids: List[str]) -> float:
        """
        Get confidence in current localization estimate.
        
        Args:
            matched_entity_ids: IDs of matched entities
            
        Returns:
            Confidence score between 0 and 1
        """
        if not matched_entity_ids:
            return 0.0
        
        # More matched entities = higher confidence
        # Could also factor in:
        # - Distance to entities (closer = more reliable)
        # - Entity detection confidence
        # - Spatial distribution of entities
        
        num_matched = len(matched_entity_ids)
        # Normalize to [0, 1] (assuming 5+ entities is very confident)
        confidence = min(1.0, num_matched / 5.0)
        
        return confidence

    def get_nearby_known_entities(
        self,
        reference_entity_id: str,
        max_distance: float = 5.0
    ) -> List[Tuple[str, float]]:
        """
        Get known entities near a reference entity using graph DB.

        Useful for predicting which entities should be visible together.

        Args:
            reference_entity_id: ID of reference entity
            max_distance: Maximum distance threshold in meters

        Returns:
            List of (entity_id, distance) tuples
        """
        if not self.entity_graph.db:
            return []

        nearby = self.entity_graph.db.get_nearby_entities(
            entity_id=reference_entity_id,
            max_distance=max_distance,
            latest_only=True,
        )

        return [(e["entity_id"], e["distance_meters"]) for e in nearby]

    def predict_visible_entities(
        self,
        current_entities: List[str],
        max_distance: float = 5.0
    ) -> List[str]:
        """
        Predict which other entities should be visible based on current entities.

        Uses distance graph to find entities that are typically near the
        currently visible entities.

        Args:
            current_entities: List of currently visible entity IDs
            max_distance: Distance threshold

        Returns:
            List of predicted entity IDs
        """
        if not self.entity_graph.db or not current_entities:
            return []

        predicted = set()
        for entity_id in current_entities:
            nearby = self.get_nearby_known_entities(entity_id, max_distance)
            for nearby_id, _ in nearby:
                if nearby_id not in current_entities:
                    predicted.add(nearby_id)

        return list(predicted)

