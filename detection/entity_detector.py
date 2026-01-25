"""
Entity detection using vision language models.

Classes:
- Entity: Detected entity with bbox, 3D position, CLIP embedding
- EntityDetector: VLM-based detection with CLIP deduplication and geometric consistency

Pipeline:
1. VLM detects entities and relations
2. CLIP embeddings computed for visual matching
3. Grid-based bbox distribution (workaround for VLM not providing boxes)
4. Geometric consistency validates matches against known distances
"""

from dataclasses import dataclass
from typing import Callable, List, Optional

import numpy as np

from utils.prompts import build_entity_detection_prompt, build_localization_prompt
from utils.parsers import parse_entity_detection_response, parse_localization_response


@dataclass
class Entity:
    """Detected entity in a frame."""
    id: str  # Unique identifier (e.g., hash or UUID)
    label: str  # Human-readable label (e.g., "red chair", "door")
    bbox: np.ndarray  # Bounding box [x1, y1, x2, y2]
    center_pixel: np.ndarray  # Center pixel [x, y]
    center_3d: Optional[np.ndarray] = None  # 3D position [x, y, z] in camera frame
    confidence: float = 1.0  # Detection confidence
    features: Optional[np.ndarray] = None  # Feature vector for matching (deprecated, use clip_embedding)
    clip_embedding: Optional[np.ndarray] = None  # CLIP visual embedding (512,)
    entity_type: str = "object"  # Entity type: person, object, location, etc.
    cropped_image: Optional[np.ndarray] = None  # Cropped image of entity


class EntityDetector:
    """Detects entities in frames using VLM or object detection."""

    def __init__(
        self,
        vlm_query_fn: Optional[Callable[[np.ndarray, str], str]] = None,
        model_name: str = "default",
        enable_deduplication: bool = True,
        entity_images_dir: Optional[str] = None,
        visual_threshold: float = 0.80,
        text_threshold: float = 0.70,
    ):
        """
        Initialize entity detector.

        Args:
            vlm_query_fn: Function that takes (image, prompt) and returns VLM response text
            model_name: Name of the detection model to use
            enable_deduplication: Whether to use CLIP-based entity deduplication
            entity_images_dir: Directory to save cropped entity images
            visual_threshold: CLIP visual similarity threshold for matching
            text_threshold: Text similarity threshold for matching
        """
        self.model_name = model_name
        self.vlm_query_fn = vlm_query_fn
        self._entity_roster: List[dict[str, str]] = []  # Known entities: [{"id": "E1", "descriptor": "..."}]
        self._rolling_summary: str = ""
        
        # Initialize deduplicator for CLIP-based matching
        self.deduplicator = None
        if enable_deduplication:
            try:
                from entity_deduplicator import EntityDeduplicator
                self.deduplicator = EntityDeduplicator(
                    visual_threshold=visual_threshold,
                    text_threshold=text_threshold,
                    use_vision_model=vlm_query_fn is not None,
                    vlm_query_fn=vlm_query_fn,
                    entity_images_dir=entity_images_dir,
                )
            except ImportError as e:
                print(f"Warning: Entity deduplication not available: {e}")

    def detect(
        self,
        rgb_image: np.ndarray,
        depth_map: Optional[np.ndarray] = None,
        camera_intrinsics: Optional[dict] = None
    ) -> List[Entity]:
        """
        Detect entities in an RGB image using VLM.

        Args:
            rgb_image: RGB image array, shape (H, W, 3)
            depth_map: Optional depth map for 3D position estimation
            camera_intrinsics: Optional camera intrinsics for depth conversion

        Returns:
            List of detected entities
        """
        if self.vlm_query_fn is None:
            # No VLM available, return empty list
            return []

        # Use VLM to detect entities
        entities = self._call_vlm(rgb_image, depth_map, camera_intrinsics)

        return entities

    def _call_vlm(
        self,
        rgb_image: np.ndarray,
        depth_map: Optional[np.ndarray] = None,
        camera_intrinsics: Optional[dict] = None
    ) -> List[Entity]:
        """
        Call vision language model to detect entities.

        Args:
            rgb_image: RGB image array
            depth_map: Optional depth map
            camera_intrinsics: Optional camera intrinsics

        Returns:
            List of detected Entity objects
        """
        # Build prompt with entity roster
        prompt = build_entity_detection_prompt(
            entity_roster=self._entity_roster,
            rolling_summary=self._rolling_summary,
        )

        # Query VLM
        response = self.vlm_query_fn(rgb_image, prompt)

        # Parse response
        parsed = parse_entity_detection_response(response)

        if "_error" in parsed:
            print(f"Warning: VLM parsing error: {parsed['_error']}")
            return []

        # Update entity roster with new entities
        for new_entity in parsed.get("new_entities", []):
            # Check if entity already exists in roster
            existing = next(
                (e for e in self._entity_roster if e["id"] == new_entity["id"]),
                None
            )
            if not existing:
                self._entity_roster.append({
                    "id": new_entity["id"],
                    "descriptor": new_entity.get("descriptor", new_entity["id"]),
                })

        # Store relations for later use
        self._latest_relations = parsed.get("relations", [])

        # Convert parsed entities to Entity objects
        entities = []
        all_entity_ids = set()

        # Add present entities
        for entity_present in parsed.get("entities_present", []):
            all_entity_ids.add(entity_present["id"])

        # Add new entities
        for new_entity in parsed.get("new_entities", []):
            all_entity_ids.add(new_entity["id"])

        # Build entity type lookup from new_entities
        entity_types = {}
        for new_entity in parsed.get("new_entities", []):
            entity_types[new_entity["id"]] = new_entity.get("type", "object")

        # Create Entity objects
        # Note: Without bounding boxes from VLM, we distribute entities across the image
        # using a grid sampling approach with depth map
        h, w = rgb_image.shape[:2]

        # Create grid of sampling positions
        entity_ids_list = list(all_entity_ids)
        grid_size = max(1, int(np.ceil(np.sqrt(len(entity_ids_list)))))

        for idx, entity_id in enumerate(entity_ids_list):
            # Find descriptor and type from roster or new entities
            descriptor = entity_id
            entity_type = entity_types.get(entity_id, "object")
            for e in self._entity_roster:
                if e["id"] == entity_id:
                    descriptor = e.get("descriptor", entity_id)
                    if "type" in e:
                        entity_type = e["type"]
                    break

            # Distribute entities across image in a grid pattern
            grid_x = idx % grid_size
            grid_y = idx // grid_size
            center_x = int((grid_x + 0.5) * w / grid_size)
            center_y = int((grid_y + 0.5) * h / grid_size)

            # Create entity with distributed bbox
            bbox_w = w // grid_size
            bbox_h = h // grid_size
            bbox = np.array([
                max(0, center_x - bbox_w//2),
                max(0, center_y - bbox_h//2),
                min(w, center_x + bbox_w//2),
                min(h, center_y + bbox_h//2)
            ])
            
            # Crop entity image and compute CLIP embedding
            cropped_image = None
            clip_embedding = None
            if self.deduplicator is not None:
                try:
                    from entity_deduplicator import crop_entity_from_image, compute_clip_embedding
                    cropped_image = crop_entity_from_image(rgb_image, bbox)
                    clip_embedding = compute_clip_embedding(cropped_image)
                    
                    # Cache in deduplicator
                    self.deduplicator.compute_and_cache_embedding(
                        entity_id=entity_id,
                        descriptor=descriptor,
                        image=cropped_image,
                    )
                except Exception as e:
                    print(f"Warning: Failed to compute embedding for {entity_id}: {e}")

            entity = Entity(
                id=entity_id,
                label=descriptor,
                bbox=bbox,
                center_pixel=np.array([center_x, center_y]),
                center_3d=None,  # Will be computed from depth if available
                confidence=parsed.get("confidence", 1.0),
                features=None,
                clip_embedding=clip_embedding,
                entity_type=entity_type,
                cropped_image=cropped_image,
            )

            # Compute 3D position from depth map if available
            if depth_map is not None and camera_intrinsics is not None:
                # Sample depth around the center pixel (average over small region)
                radius = 5
                y_min = max(0, center_y - radius)
                y_max = min(h, center_y + radius + 1)
                x_min = max(0, center_x - radius)
                x_max = min(w, center_x + radius + 1)

                depth_region = depth_map[y_min:y_max, x_min:x_max]
                # Filter valid depths
                valid = (depth_region > 0.1) & (depth_region < 50.0) & np.isfinite(depth_region)

                if np.any(valid):
                    depth = np.mean(depth_region[valid])
                    if depth > 0:
                        entity.center_3d = self._pixel_to_3d(
                            center_x, center_y, depth, camera_intrinsics
                        )

            entities.append(entity)

        return entities

    def _pixel_to_3d(
        self,
        x: int,
        y: int,
        depth: float,
        camera_intrinsics: dict
    ) -> np.ndarray:
        """
        Convert pixel coordinates and depth to 3D position.

        Args:
            x: Pixel x coordinate
            y: Pixel y coordinate
            depth: Depth value in meters
            camera_intrinsics: Dict with 'fx', 'fy', 'cx', 'cy'

        Returns:
            3D position [x, y, z] in camera frame
        """
        fx = camera_intrinsics.get("fx", 525.0)
        fy = camera_intrinsics.get("fy", 525.0)
        cx = camera_intrinsics.get("cx", 319.5)
        cy = camera_intrinsics.get("cy", 239.5)

        z = depth
        x_3d = (x - cx) * z / fx
        y_3d = (y - cy) * z / fy

        return np.array([x_3d, y_3d, z])

    def set_entity_roster(self, roster: List[dict[str, str]]) -> None:
        """
        Set the entity roster.

        Args:
            roster: List of dicts with 'id' and 'descriptor' keys
        """
        self._entity_roster = roster
    
    def load_embeddings_from_db(self, db) -> None:
        """
        Load cached embeddings from EntityGraphDB.
        
        This should be called after the database is initialized to load
        existing entity embeddings for faster matching.
        
        Args:
            db: EntityGraphDB instance
        """
        if self.deduplicator is not None and db is not None:
            self.deduplicator.load_embeddings_from_db(db)
            print(f"Loaded {len(self.deduplicator.entity_visual_embeddings)} entity embeddings from database")

    def get_entity_roster(self) -> List[dict[str, str]]:
        """Get the current entity roster."""
        return self._entity_roster

    def update_rolling_summary(self, summary: str) -> None:
        """
        Update the rolling summary of what has been seen.

        Args:
            summary: Text summary of observations
        """
        self._rolling_summary = summary

    def get_rolling_summary(self) -> str:
        """Get the current rolling summary."""
        return self._rolling_summary

    def get_latest_relations(self) -> list[dict]:
        """
        Get relations from the most recent detection.

        Returns:
            List of relation dicts with 'type', 'subject', 'object', 'confidence'
        """
        return getattr(self, '_latest_relations', [])

    def match_entity(
        self,
        new_entity: Entity,
        known_entities: List[Entity],
        detected_entities: List[Entity] = None,
        entity_graph_db = None,
        rgb_image: Optional[np.ndarray] = None,
        threshold: float = 0.5
    ) -> Optional[Entity]:
        """
        Match a new entity to previously seen entities.

        Uses CLIP embeddings for fast matching, with VLM fallback for ambiguous cases.
        Includes geometric consistency checking against other visible entities.

        Args:
            new_entity: Newly detected entity
            known_entities: List of known entities
            detected_entities: All detected entities in current frame (for geometric consistency)
            entity_graph_db: EntityGraphDB instance (for geometric consistency)
            rgb_image: Optional image (used for VLM fallback)
            threshold: Similarity threshold for matching

        Returns:
            Matched entity or None
        """
        if not known_entities:
            return None

        candidate_matches = []

        # Try CLIP-based matching first (fast, no API calls)
        if self.deduplicator is not None:
            # Build roster for deduplicator
            existing_roster = [
                {
                    "id": e.id,
                    "descriptor": e.label,
                    "type": getattr(e, "entity_type", "object"),
                }
                for e in known_entities
            ]

            # Ensure known entities have cached embeddings
            for known_entity in known_entities:
                if known_entity.id not in self.deduplicator.entity_visual_embeddings:
                    if known_entity.clip_embedding is not None:
                        self.deduplicator.entity_visual_embeddings[known_entity.id] = known_entity.clip_embedding
                    elif known_entity.cropped_image is not None:
                        self.deduplicator.compute_and_cache_embedding(
                            entity_id=known_entity.id,
                            descriptor=known_entity.label,
                            image=known_entity.cropped_image,
                        )

            # Find match using deduplicator
            matched_id, score = self.deduplicator.find_matching_entity(
                new_entity_id=new_entity.id,
                new_descriptor=new_entity.label,
                new_entity_type=getattr(new_entity, "entity_type", "object"),
                existing_roster=existing_roster,
                new_image=new_entity.cropped_image,
                new_bbox=new_entity.bbox,
                full_image=rgb_image,
            )

            if matched_id is not None:
                for known_entity in known_entities:
                    if known_entity.id == matched_id:
                        candidate_matches.append((known_entity, score))

        # If no CLIP match, try VLM-based matching
        if not candidate_matches and self.vlm_query_fn and rgb_image is not None:
            vlm_match = self._vlm_match_entity(new_entity, known_entities, rgb_image, threshold)
            if vlm_match:
                candidate_matches.append((vlm_match, threshold))

        # If no VLM match, try simple label matching
        if not candidate_matches:
            for known_entity in known_entities:
                similarity = self._compute_similarity(new_entity, known_entity)
                if similarity >= threshold:
                    candidate_matches.append((known_entity, similarity))

        # Apply geometric consistency check if we have database and multiple detected entities
        if candidate_matches and entity_graph_db and detected_entities and len(detected_entities) > 1:
            best_match = None
            best_score = -1.0

            for candidate, match_score in candidate_matches:
                consistency_score = self._check_geometric_consistency(
                    new_entity, candidate, detected_entities, entity_graph_db
                )
                # Combine match score with geometric consistency
                combined_score = 0.6 * match_score + 0.4 * consistency_score
                if combined_score > best_score:
                    best_score = combined_score
                    best_match = candidate

            return best_match if best_score >= threshold else None

        # No geometric check - return best candidate
        if candidate_matches:
            return max(candidate_matches, key=lambda x: x[1])[0]

        return None

    def _check_geometric_consistency(
        self,
        new_entity: Entity,
        candidate_match: Entity,
        detected_entities: List[Entity],
        entity_graph_db
    ) -> float:
        """
        Check geometric consistency between new entity and candidate match.

        Verifies that distances to other visible entities match known distances in database.

        Args:
            new_entity: Newly detected entity
            candidate_match: Candidate entity from database
            detected_entities: All detected entities in current frame
            entity_graph_db: EntityGraphDB instance

        Returns:
            Consistency score between 0 and 1
        """
        # Get known distances from database for candidate entity
        known_distances = {}
        nearby = entity_graph_db.get_nearby_entities(
            entity_id=candidate_match.id,
            max_distance=10.0,
            latest_only=True
        )
        for neighbor in nearby:
            known_distances[neighbor["entity_id"]] = neighbor["distance_meters"]

        if not known_distances:
            return 0.5

        # Calculate distances to other detected entities
        consistency_scores = []
        for detected in detected_entities:
            if detected.id == new_entity.id:
                continue
            if detected.id not in known_distances:
                continue
            if new_entity.center_3d is None or detected.center_3d is None:
                continue

            # Compute observed distance
            observed_dist = np.linalg.norm(new_entity.center_3d - detected.center_3d)
            expected_dist = known_distances[detected.id]

            # Calculate consistency (1.0 if distances match, decreases with difference)
            dist_error = abs(observed_dist - expected_dist)
            tolerance = max(0.5, 0.2 * expected_dist)  # 20% tolerance or 0.5m minimum
            if dist_error < tolerance:
                consistency_scores.append(1.0 - (dist_error / tolerance))
            else:
                consistency_scores.append(0.0)

        if not consistency_scores:
            return 0.5

        return np.mean(consistency_scores)

    def _vlm_match_entity(
        self,
        new_entity: Entity,
        known_entities: List[Entity],
        rgb_image: np.ndarray,
        threshold: float
    ) -> Optional[Entity]:
        """
        Use VLM to match entity to known entities.

        Args:
            new_entity: Newly detected entity
            known_entities: List of known entities
            rgb_image: Image for VLM
            threshold: Confidence threshold

        Returns:
            Matched entity or None
        """
        # Build known entities dict
        known_dict = {e.id: e.label for e in known_entities}

        # Build prompt
        prompt = build_localization_prompt(
            detected_entities=[new_entity.label],
            known_entities=known_dict,
        )

        # Query VLM
        response = self.vlm_query_fn(rgb_image, prompt)
        matches = parse_localization_response(response)

        # Find best match
        for match in matches:
            if match.get("confidence", 0.0) >= threshold:
                matched_id = match.get("matched_id")
                for known_entity in known_entities:
                    if known_entity.id == matched_id:
                        return known_entity

        return None

    def _compute_similarity(self, entity1: Entity, entity2: Entity) -> float:
        """
        Compute similarity between two entities.
        
        Returns:
            Similarity score between 0 and 1
        """
        # TODO: Implement actual similarity computation
        # Could combine:
        # - Visual feature cosine similarity
        # - Label similarity (string matching or semantic)
        # - Spatial similarity (if positions are known)
        
        # Placeholder: simple label matching
        if entity1.label.lower() == entity2.label.lower():
            return 0.9
        return 0.0

