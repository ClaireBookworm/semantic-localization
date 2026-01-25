"""
Entity Graph Database for storing and querying entity relationships.

Classes:
- EntityGraphDB: SQLite database for entity graphs

Three Graph Types:
1. Relations Graph: Interactions between entities (holds, looks_at, talks_to)
2. Distance Graph: Spatial distances between entities
3. Semantic Graph: Conceptual relationships (goes_with, part_of, used_for)

Key Features:
- Graph signatures for place recognition (get_entity_signature, compare_signatures)
- Distance-based queries (get_nearby_entities)
- Relation queries (get_relations)
- CLIP embedding storage
"""

import json
import logging
from pathlib import Path
import sqlite3
import threading
from typing import Any


logger = logging.getLogger(__name__)


class EntityGraphDB:
    """
    SQLite-based graph database for entity relationships.

    Thread-safe implementation using connection-per-thread pattern.
    All graphs share the same entity nodes but maintain separate edge tables.
    """

    def __init__(self, db_path: str | Path) -> None:
        """
        Initialize the entity graph database.

        Args:
            db_path: Path to the SQLite database file
        """
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)

        # Thread-local storage for connections
        self._local = threading.local()

        # Initialize schema
        self._init_schema()

        logger.info(f"EntityGraphDB initialized at {self.db_path}")

    def _get_connection(self) -> sqlite3.Connection:
        """Get thread-local database connection."""
        if not hasattr(self._local, "conn"):
            self._local.conn = sqlite3.connect(str(self.db_path))
            self._local.conn.row_factory = sqlite3.Row
        return self._local.conn

    def _init_schema(self) -> None:
        """Initialize database schema."""
        conn = self._get_connection()
        cursor = conn.cursor()

        # Entities table (shared nodes)
        cursor.execute("""
            CREATE TABLE IF NOT EXISTS entities (
                entity_id TEXT PRIMARY KEY,
                entity_type TEXT NOT NULL,
                descriptor TEXT,
                first_seen_ts REAL NOT NULL,
                last_seen_ts REAL NOT NULL,
                metadata TEXT
            )
        """)
        cursor.execute(
            "CREATE INDEX IF NOT EXISTS idx_entities_first_seen ON entities(first_seen_ts)"
        )
        cursor.execute(
            "CREATE INDEX IF NOT EXISTS idx_entities_last_seen ON entities(last_seen_ts)"
        )

        # Relations table (Graph 1: Interactions)
        cursor.execute("""
            CREATE TABLE IF NOT EXISTS relations (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                relation_type TEXT NOT NULL,
                subject_id TEXT NOT NULL,
                object_id TEXT NOT NULL,
                confidence REAL DEFAULT 1.0,
                timestamp_s REAL NOT NULL,
                evidence TEXT,
                notes TEXT,
                FOREIGN KEY (subject_id) REFERENCES entities(entity_id),
                FOREIGN KEY (object_id) REFERENCES entities(entity_id)
            )
        """)
        cursor.execute("CREATE INDEX IF NOT EXISTS idx_relations_subject ON relations(subject_id)")
        cursor.execute("CREATE INDEX IF NOT EXISTS idx_relations_object ON relations(object_id)")
        cursor.execute("CREATE INDEX IF NOT EXISTS idx_relations_type ON relations(relation_type)")
        cursor.execute("CREATE INDEX IF NOT EXISTS idx_relations_time ON relations(timestamp_s)")

        # Distances table (Graph 2: Spatial)
        cursor.execute("""
            CREATE TABLE IF NOT EXISTS distances (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                entity_a_id TEXT NOT NULL,
                entity_b_id TEXT NOT NULL,
                distance_meters REAL,
                distance_category TEXT,
                confidence REAL DEFAULT 1.0,
                timestamp_s REAL NOT NULL,
                method TEXT,
                FOREIGN KEY (entity_a_id) REFERENCES entities(entity_id),
                FOREIGN KEY (entity_b_id) REFERENCES entities(entity_id)
            )
        """)
        cursor.execute(
            "CREATE INDEX IF NOT EXISTS idx_distances_pair ON distances(entity_a_id, entity_b_id)"
        )
        cursor.execute("CREATE INDEX IF NOT EXISTS idx_distances_time ON distances(timestamp_s)")

        # Semantic relations table (Graph 3: Knowledge)
        cursor.execute("""
            CREATE TABLE IF NOT EXISTS semantic_relations (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                relation_type TEXT NOT NULL,
                entity_a_id TEXT NOT NULL,
                entity_b_id TEXT NOT NULL,
                confidence REAL DEFAULT 1.0,
                learned_from TEXT,
                first_observed_ts REAL NOT NULL,
                last_observed_ts REAL NOT NULL,
                observation_count INTEGER DEFAULT 1,
                FOREIGN KEY (entity_a_id) REFERENCES entities(entity_id),
                FOREIGN KEY (entity_b_id) REFERENCES entities(entity_id)
            )
        """)
        cursor.execute(
            "CREATE INDEX IF NOT EXISTS idx_semantic_pair ON semantic_relations(entity_a_id, entity_b_id)"
        )
        cursor.execute(
            "CREATE INDEX IF NOT EXISTS idx_semantic_type ON semantic_relations(relation_type)"
        )

        conn.commit()

    def upsert_entity(
        self,
        entity_id: str,
        entity_type: str,
        descriptor: str,
        timestamp_s: float,
        metadata: dict[str, Any] | None = None,
    ) -> None:
        """
        Insert or update an entity.

        Args:
            entity_id: Unique entity identifier (e.g., "E1")
            entity_type: Type of entity (person, object, location, etc.)
            descriptor: Text description of the entity
            timestamp_s: Timestamp when entity was observed
            metadata: Optional additional metadata
        """
        conn = self._get_connection()
        cursor = conn.cursor()

        metadata_json = json.dumps(metadata) if metadata else None

        cursor.execute(
            """
            INSERT INTO entities (entity_id, entity_type, descriptor, first_seen_ts, last_seen_ts, metadata)
            VALUES (?, ?, ?, ?, ?, ?)
            ON CONFLICT(entity_id) DO UPDATE SET
                last_seen_ts = ?,
                descriptor = COALESCE(excluded.descriptor, descriptor),
                metadata = COALESCE(excluded.metadata, metadata)
        """,
            (
                entity_id,
                entity_type,
                descriptor,
                timestamp_s,
                timestamp_s,
                metadata_json,
                timestamp_s,
            ),
        )

        conn.commit()
        logger.debug(f"Upserted entity {entity_id} (type={entity_type})")

    def get_entity(self, entity_id: str) -> dict[str, Any] | None:
        """Get an entity by ID."""
        conn = self._get_connection()
        cursor = conn.cursor()

        cursor.execute("SELECT * FROM entities WHERE entity_id = ?", (entity_id,))
        row = cursor.fetchone()

        if row is None:
            return None

        return {
            "entity_id": row["entity_id"],
            "entity_type": row["entity_type"],
            "descriptor": row["descriptor"],
            "first_seen_ts": row["first_seen_ts"],
            "last_seen_ts": row["last_seen_ts"],
            "metadata": json.loads(row["metadata"]) if row["metadata"] else None,
        }

    def get_all_entities(self, entity_type: str | None = None) -> list[dict[str, Any]]:
        """Get all entities, optionally filtered by type."""
        conn = self._get_connection()
        cursor = conn.cursor()

        if entity_type:
            cursor.execute(
                "SELECT * FROM entities WHERE entity_type = ? ORDER BY last_seen_ts DESC",
                (entity_type,),
            )
        else:
            cursor.execute("SELECT * FROM entities ORDER BY last_seen_ts DESC")

        rows = cursor.fetchall()
        return [
            {
                "entity_id": row["entity_id"],
                "entity_type": row["entity_type"],
                "descriptor": row["descriptor"],
                "first_seen_ts": row["first_seen_ts"],
                "last_seen_ts": row["last_seen_ts"],
                "metadata": json.loads(row["metadata"]) if row["metadata"] else None,
            }
            for row in rows
        ]

    def add_relation(
        self,
        relation_type: str,
        subject_id: str,
        object_id: str,
        confidence: float,
        timestamp_s: float,
        evidence: list[str] | None = None,
        notes: str | None = None,
    ) -> None:
        """
        Add a relation between two entities.

        Args:
            relation_type: Type of relation (holds, looks_at, talks_to, etc.)
            subject_id: Subject entity ID
            object_id: Object entity ID
            confidence: Confidence score (0.0 to 1.0)
            timestamp_s: Timestamp when relation was observed
            evidence: Optional list of evidence strings
            notes: Optional notes
        """
        conn = self._get_connection()
        cursor = conn.cursor()

        evidence_json = json.dumps(evidence) if evidence else None

        cursor.execute(
            """
            INSERT INTO relations (relation_type, subject_id, object_id, confidence, timestamp_s, evidence, notes)
            VALUES (?, ?, ?, ?, ?, ?, ?)
        """,
            (relation_type, subject_id, object_id, confidence, timestamp_s, evidence_json, notes),
        )

        conn.commit()
        logger.debug(f"Added relation: {subject_id} --{relation_type}--> {object_id}")

    def add_distance(
        self,
        entity_a_id: str,
        entity_b_id: str,
        distance_meters: float | None,
        distance_category: str | None,
        confidence: float,
        timestamp_s: float,
        method: str,
    ) -> None:
        """
        Add distance measurement between two entities.

        Args:
            entity_a_id: First entity ID
            entity_b_id: Second entity ID
            distance_meters: Distance in meters (can be None if only categorical)
            distance_category: Category (near/medium/far)
            confidence: Confidence score
            timestamp_s: Timestamp of measurement
            method: Method used (vlm, depth_estimation, bbox)
        """
        conn = self._get_connection()
        cursor = conn.cursor()

        # Normalize order to avoid duplicates (store alphabetically)
        if entity_a_id > entity_b_id:
            entity_a_id, entity_b_id = entity_b_id, entity_a_id

        cursor.execute(
            """
            INSERT INTO distances (entity_a_id, entity_b_id, distance_meters, distance_category,
                                   confidence, timestamp_s, method)
            VALUES (?, ?, ?, ?, ?, ?, ?)
        """,
            (
                entity_a_id,
                entity_b_id,
                distance_meters,
                distance_category,
                confidence,
                timestamp_s,
                method,
            ),
        )

        conn.commit()
        logger.debug(
            f"Added distance: {entity_a_id} <--> {entity_b_id}: {distance_meters}m ({distance_category})"
        )

    def get_distance(
        self,
        entity_a_id: str,
        entity_b_id: str,
    ) -> dict[str, Any] | None:
        """Get most recent distance between two entities."""
        conn = self._get_connection()
        cursor = conn.cursor()

        # Normalize order
        if entity_a_id > entity_b_id:
            entity_a_id, entity_b_id = entity_b_id, entity_a_id

        cursor.execute(
            """
            SELECT * FROM distances
            WHERE entity_a_id = ? AND entity_b_id = ?
            ORDER BY timestamp_s DESC
            LIMIT 1
        """,
            (entity_a_id, entity_b_id),
        )

        row = cursor.fetchone()
        if row is None:
            return None

        return {
            "entity_a_id": row["entity_a_id"],
            "entity_b_id": row["entity_b_id"],
            "distance_meters": row["distance_meters"],
            "distance_category": row["distance_category"],
            "confidence": row["confidence"],
            "timestamp_s": row["timestamp_s"],
            "method": row["method"],
        }

    def get_nearby_entities(
        self,
        entity_id: str,
        max_distance: float,
        latest_only: bool = True,
    ) -> list[dict[str, Any]]:
        """
        Find entities within a distance threshold.

        Args:
            entity_id: Reference entity ID
            max_distance: Maximum distance in meters
            latest_only: If True, use only latest measurements

        Returns:
            List of nearby entities with distances
        """
        conn = self._get_connection()
        cursor = conn.cursor()

        if latest_only:
            # Get latest distance for each pair
            query = """
                SELECT d.*, e.entity_type, e.descriptor
                FROM distances d
                INNER JOIN entities e ON (
                    CASE
                        WHEN d.entity_a_id = ? THEN e.entity_id = d.entity_b_id
                        WHEN d.entity_b_id = ? THEN e.entity_id = d.entity_a_id
                    END
                )
                WHERE (d.entity_a_id = ? OR d.entity_b_id = ?)
                  AND d.distance_meters IS NOT NULL
                  AND d.distance_meters <= ?
                  AND d.id IN (
                      SELECT MAX(id) FROM distances
                      WHERE (entity_a_id = d.entity_a_id AND entity_b_id = d.entity_b_id)
                      GROUP BY entity_a_id, entity_b_id
                  )
                ORDER BY d.distance_meters ASC
            """
            cursor.execute(query, (entity_id, entity_id, entity_id, entity_id, max_distance))
        else:
            query = """
                SELECT d.*, e.entity_type, e.descriptor
                FROM distances d
                INNER JOIN entities e ON (
                    CASE
                        WHEN d.entity_a_id = ? THEN e.entity_id = d.entity_b_id
                        WHEN d.entity_b_id = ? THEN e.entity_id = d.entity_a_id
                    END
                )
                WHERE (d.entity_a_id = ? OR d.entity_b_id = ?)
                  AND d.distance_meters IS NOT NULL
                  AND d.distance_meters <= ?
                ORDER BY d.distance_meters ASC
            """
            cursor.execute(query, (entity_id, entity_id, entity_id, entity_id, max_distance))

        rows = cursor.fetchall()
        return [
            {
                "entity_id": row["entity_b_id"]
                if row["entity_a_id"] == entity_id
                else row["entity_a_id"],
                "entity_type": row["entity_type"],
                "descriptor": row["descriptor"],
                "distance_meters": row["distance_meters"],
                "distance_category": row["distance_category"],
                "confidence": row["confidence"],
                "timestamp_s": row["timestamp_s"],
            }
            for row in rows
        ]

    def get_entity_distance_from_robot(
        self,
        entity_id: str,
        robot_position: list[float] | tuple[float, float, float],
    ) -> dict[str, Any] | None:
        """
        Get distance from robot to an entity using stored 3D positions.
        
        Args:
            entity_id: Entity ID
            robot_position: Robot 3D position [x, y, z] in meters
            
        Returns:
            Dict with distance info, or None if entity not found or no 3D position stored
        """
        import json
        import math
        
        entity = self.get_entity(entity_id)
        if entity is None:
            return None
            
        # Get entity 3D position from metadata
        metadata = json.loads(entity.get("metadata", "{}"))
        entity_3d = metadata.get("center_3d")
        
        if entity_3d is None:
            return None
            
        # Compute Euclidean distance
        dx = entity_3d[0] - robot_position[0]
        dy = entity_3d[1] - robot_position[1]
        dz = entity_3d[2] - robot_position[2]
        distance = math.sqrt(dx*dx + dy*dy + dz*dz)
        
        # Categorize
        if distance < 1.0:
            category = "near"
        elif distance < 3.0:
            category = "medium"
        else:
            category = "far"
            
        return {
            "entity_id": entity_id,
            "descriptor": entity.get("descriptor"),
            "distance_meters": distance,
            "distance_category": category,
            "entity_3d": entity_3d,
            "robot_3d": list(robot_position),
        }
    
    def get_all_entity_distances_from_robot(
        self,
        robot_position: list[float] | tuple[float, float, float],
        max_distance: float | None = None,
    ) -> list[dict[str, Any]]:
        """
        Get distances from robot to all entities.
        
        Args:
            robot_position: Robot 3D position [x, y, z] in meters
            max_distance: Optional maximum distance filter
            
        Returns:
            List of dicts with distance info, sorted by distance
        """
        entities = self.get_all_entities()
        results = []
        
        for entity in entities:
            entity_id = entity["entity_id"]
            dist_info = self.get_entity_distance_from_robot(entity_id, robot_position)
            if dist_info is not None:
                if max_distance is None or dist_info["distance_meters"] <= max_distance:
                    results.append(dist_info)
        
        # Sort by distance
        results.sort(key=lambda x: x["distance_meters"])
        return results

    def get_entity_signature(
        self,
        entity_id: str,
        max_distance: float = 5.0,
        max_relations: int = 10
    ) -> dict[str, Any]:
        """
        Get entity signature: local neighborhood structure for matching.

        Args:
            entity_id: Entity ID
            max_distance: Max distance for nearby entities
            max_relations: Max relations to include

        Returns:
            Signature dict with nearby entities, distances, and relations
        """
        entity = self.get_entity(entity_id)
        if not entity:
            return {"entity_id": entity_id, "exists": False}

        # Get nearby entities with distances
        nearby = self.get_nearby_entities(entity_id, max_distance, latest_only=True)
        nearby_sig = [
            {
                "entity_id": n["entity_id"],
                "entity_type": n["entity_type"],
                "distance": n["distance_meters"],
                "category": n["distance_category"]
            }
            for n in nearby
        ]

        # Get relations (if implemented)
        conn = self._get_connection()
        cursor = conn.cursor()
        cursor.execute(
            """
            SELECT relation_type, subject_id, object_id
            FROM relations
            WHERE subject_id = ? OR object_id = ?
            ORDER BY timestamp_s DESC
            LIMIT ?
            """,
            (entity_id, entity_id, max_relations)
        )

        relations_sig = [
            {
                "type": row["relation_type"],
                "subject": row["subject_id"],
                "object": row["object_id"],
                "direction": "outgoing" if row["subject_id"] == entity_id else "incoming"
            }
            for row in cursor.fetchall()
        ]

        return {
            "entity_id": entity_id,
            "entity_type": entity["entity_type"],
            "descriptor": entity["descriptor"],
            "nearby": nearby_sig,
            "relations": relations_sig,
            "exists": True
        }

    def compare_signatures(
        self,
        sig1: dict[str, Any],
        sig2: dict[str, Any]
    ) -> float:
        """
        Compare two entity signatures for similarity.

        Returns:
            Similarity score 0.0-1.0
        """
        if not sig1.get("exists") or not sig2.get("exists"):
            return 0.0

        score = 0.0
        weights_sum = 0.0

        # Compare entity types
        if sig1["entity_type"] == sig2["entity_type"]:
            score += 0.2
        weights_sum += 0.2

        # Compare nearby entities (geometric structure)
        nearby1 = {n["entity_id"]: n for n in sig1.get("nearby", [])}
        nearby2 = {n["entity_id"]: n for n in sig2.get("nearby", [])}

        common_neighbors = set(nearby1.keys()) & set(nearby2.keys())
        if nearby1 or nearby2:
            jaccard = len(common_neighbors) / len(set(nearby1.keys()) | set(nearby2.keys()))
            score += 0.5 * jaccard

            # Compare distances to common neighbors
            if common_neighbors:
                dist_consistency = 0.0
                for neighbor_id in common_neighbors:
                    d1 = nearby1[neighbor_id]["distance"]
                    d2 = nearby2[neighbor_id]["distance"]
                    dist_consistency += 1.0 / (1.0 + abs(d1 - d2))
                score += 0.3 * (dist_consistency / len(common_neighbors))

        weights_sum += 0.8

        return score / weights_sum if weights_sum > 0 else 0.0

    def get_stats(self) -> dict[str, Any]:
        """Get database statistics."""
        conn = self._get_connection()
        cursor = conn.cursor()

        cursor.execute("SELECT COUNT(*) as count FROM entities")
        entity_count = cursor.fetchone()["count"]

        cursor.execute("SELECT COUNT(*) as count FROM relations")
        relation_count = cursor.fetchone()["count"]

        cursor.execute("SELECT COUNT(*) as count FROM distances")
        distance_count = cursor.fetchone()["count"]

        cursor.execute("SELECT COUNT(*) as count FROM semantic_relations")
        semantic_count = cursor.fetchone()["count"]

        return {
            "entities": entity_count,
            "relations": relation_count,
            "distances": distance_count,
            "semantic_relations": semantic_count,
        }

    def commit(self) -> None:
        """Commit all pending transactions and ensure data is flushed to disk."""
        if hasattr(self._local, "conn"):
            conn = self._local.conn
            conn.commit()
            # Force checkpoint to ensure WAL data is written to main database file
            try:
                conn.execute("PRAGMA wal_checkpoint(FULL)")
            except Exception:
                pass  # Ignore if WAL is not enabled

    def close(self) -> None:
        """Close database connection."""
        if hasattr(self._local, "conn"):
            self._local.conn.close()
            del self._local.conn
