"""Navigation using entity graph traversal."""

from typing import List, Optional, Tuple

import numpy as np

from entity_graph import EntityGraph


class Navigator:
    """
    Navigation system using entity graph traversal.
    
    Can plan paths from one location to another by traversing
    the entity graph.
    """

    def __init__(self, entity_graph: EntityGraph):
        """
        Initialize navigator.
        
        Args:
            entity_graph: The entity graph for navigation
        """
        self.entity_graph = entity_graph

    def plan_path(
        self, 
        start_entity_id: str, 
        goal_entity_id: str,
        max_depth: int = 20
    ) -> Optional[List[str]]:
        """
        Plan a path from start entity to goal entity.
        
        Args:
            start_entity_id: Starting entity ID
            goal_entity_id: Target entity ID
            max_depth: Maximum search depth
            
        Returns:
            List of entity IDs forming the path, or None if no path found
        """
        return self.entity_graph.get_path(start_entity_id, goal_entity_id, max_depth)

    def get_path_distance(self, path: List[str]) -> float:
        """
        Compute total distance along a path.
        
        Args:
            path: List of entity IDs forming the path
            
        Returns:
            Total distance in meters
        """
        if len(path) < 2:
            return 0.0

        total_distance = 0.0
        for i in range(len(path) - 1):
            edge_key = (path[i], path[i+1])
            if edge_key in self.entity_graph.edges:
                edge = self.entity_graph.edges[edge_key]
                total_distance += edge.distance
            else:
                # Path is invalid
                return float('inf')

        return total_distance

    def find_nearest_entity(
        self, 
        current_entity_id: str,
        target_entities: List[str]
    ) -> Optional[Tuple[str, float]]:
        """
        Find the nearest target entity from current position.
        
        Args:
            current_entity_id: Current entity ID
            target_entities: List of candidate target entity IDs
            
        Returns:
            Tuple of (nearest_entity_id, distance) or None if unreachable
        """
        if not target_entities:
            return None

        best_entity = None
        best_distance = float('inf')

        for target_id in target_entities:
            path = self.plan_path(current_entity_id, target_id)
            if path:
                distance = self.get_path_distance(path)
                if distance < best_distance:
                    best_distance = distance
                    best_entity = target_id

        if best_entity is None:
            return None

        return (best_entity, best_distance)

    def get_navigation_waypoints(
        self, 
        start_entity_id: str,
        goal_entity_id: str
    ) -> List[Tuple[str, np.ndarray]]:
        """
        Get waypoints for navigation along a path.
        
        Args:
            start_entity_id: Starting entity ID
            goal_entity_id: Target entity ID
            
        Returns:
            List of (entity_id, 3d_position) tuples for waypoints
        """
        path = self.plan_path(start_entity_id, goal_entity_id)
        if not path:
            return []

        waypoints = []
        for entity_id in path:
            entity = self.entity_graph.entities.get(entity_id)
            if entity and entity.center_3d is not None:
                waypoints.append((entity_id, entity.center_3d))

        return waypoints

    def suggest_next_waypoint(
        self,
        current_entity_id: str,
        goal_entity_id: str
    ) -> Optional[str]:
        """
        Suggest the next entity to navigate towards.
        
        Args:
            current_entity_id: Current entity ID
            goal_entity_id: Target entity ID
            
        Returns:
            Next entity ID to navigate to, or None if already at goal
        """
        path = self.plan_path(current_entity_id, goal_entity_id)
        if not path or len(path) < 2:
            return None

        # Return the next entity in the path
        return path[1]  # path[0] is current, path[1] is next

