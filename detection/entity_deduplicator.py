"""
Entity deduplication using CLIP visual embeddings and text embeddings.
For ambiguous cases, optionally uses a vision model to explicitly compare entities.
"""

import json
import os
from pathlib import Path
from typing import Any, Callable, Optional

import numpy as np

# Lazy imports for optional dependencies
CLIP_AVAILABLE = False
_clip_model = None
_clip_preprocess = None
_clip_device = None


def _load_clip():
    """Lazy-load CLIP model."""
    global CLIP_AVAILABLE, _clip_model, _clip_preprocess, _clip_device
    
    if _clip_model is not None:
        return _clip_model, _clip_preprocess, _clip_device
    
    try:
        import torch
        import clip
        CLIP_AVAILABLE = True
        _clip_device = "cuda" if torch.cuda.is_available() else "cpu"
        _clip_model, _clip_preprocess = clip.load("ViT-B/32", device=_clip_device)
        return _clip_model, _clip_preprocess, _clip_device
    except ImportError:
        CLIP_AVAILABLE = False
        return None, None, None


def compute_clip_embedding(image: np.ndarray) -> Optional[np.ndarray]:
    """
    Compute CLIP embedding for an image array.
    
    Args:
        image: RGB image array (H, W, 3) uint8
        
    Returns:
        Normalized CLIP embedding (512,) or None if CLIP unavailable
    """
    model, preprocess, device = _load_clip()
    if model is None:
        return None
    
    try:
        import torch
        from PIL import Image as PILImage
        
        # Convert numpy array to PIL Image
        if isinstance(image, np.ndarray):
            if image.dtype != np.uint8:
                image = (image * 255).astype(np.uint8) if image.max() <= 1.0 else image.astype(np.uint8)
            pil_image = PILImage.fromarray(image)
        else:
            pil_image = image
        
        # Preprocess and encode
        img_tensor = preprocess(pil_image).unsqueeze(0).to(device)
        with torch.no_grad():
            emb = model.encode_image(img_tensor).cpu().numpy()[0]
            emb = emb / np.linalg.norm(emb)  # Normalize
        return emb.astype(np.float32)
    except Exception as e:
        print(f"Warning: Failed to compute CLIP embedding: {e}")
        return None


def compute_clip_text_embedding(text: str) -> Optional[np.ndarray]:
    """
    Compute CLIP text embedding.
    
    Args:
        text: Text to embed
        
    Returns:
        Normalized CLIP text embedding (512,) or None if CLIP unavailable
    """
    model, preprocess, device = _load_clip()
    if model is None:
        return None
    
    try:
        import torch
        import clip
        
        text_tokens = clip.tokenize([text]).to(device)
        with torch.no_grad():
            emb = model.encode_text(text_tokens).cpu().numpy()[0]
            emb = emb / np.linalg.norm(emb)
        return emb.astype(np.float32)
    except Exception as e:
        print(f"Warning: Failed to compute CLIP text embedding: {e}")
        return None


def crop_entity_from_image(
    image: np.ndarray,
    bbox: np.ndarray,
    padding: int = 10
) -> np.ndarray:
    """
    Crop entity region from image using bounding box.
    
    Args:
        image: Full RGB image (H, W, 3)
        bbox: Bounding box [x1, y1, x2, y2]
        padding: Padding around bbox in pixels
        
    Returns:
        Cropped image region
    """
    h, w = image.shape[:2]
    x1, y1, x2, y2 = bbox
    
    # Add padding and clamp
    x1 = max(0, int(x1) - padding)
    y1 = max(0, int(y1) - padding)
    x2 = min(w, int(x2) + padding)
    y2 = min(h, int(y2) + padding)
    
    # Ensure valid region
    if x2 <= x1 or y2 <= y1:
        return image  # Return full image if bbox invalid
    
    return image[y1:y2, x1:x2].copy()


class EntityDeduplicator:
    """
    Handles entity deduplication using visual (CLIP) and text embedding similarity.
    Caches embeddings to avoid recomputation.
    """
    
    def __init__(
        self,
        *,
        visual_threshold: float = 0.80,
        text_threshold: float = 0.70,
        visual_weight: float = 0.6,
        text_weight: float = 0.4,
        use_vision_model: bool = False,
        vlm_query_fn: Optional[Callable[[np.ndarray, str], str]] = None,
        entity_images_dir: Optional[str] = None,
    ):
        """
        Initialize entity deduplicator.
        
        Args:
            visual_threshold: Min CLIP visual similarity for match
            text_threshold: Min text similarity for match
            visual_weight: Weight for visual similarity in combined score
            text_weight: Weight for text similarity in combined score
            use_vision_model: Whether to use VLM for ambiguous cases
            vlm_query_fn: VLM query function for ambiguous cases
            entity_images_dir: Directory to save entity crop images
        """
        self.visual_threshold = visual_threshold
        self.text_threshold = text_threshold
        self.visual_weight = visual_weight
        self.text_weight = text_weight
        self.use_vision_model = use_vision_model
        self.vlm_query_fn = vlm_query_fn
        
        # Cache for embeddings
        self.entity_visual_embeddings: dict[str, np.ndarray] = {}
        self.entity_text_embeddings: dict[str, np.ndarray] = {}
        self.entity_images: dict[str, np.ndarray] = {}  # Cropped images
        self.entity_image_paths: dict[str, Path] = {}
        
        # Setup image storage directory
        if entity_images_dir:
            self.images_dir = Path(entity_images_dir)
            self.images_dir.mkdir(parents=True, exist_ok=True)
        else:
            self.images_dir = None
    
    def compute_and_cache_embedding(
        self,
        entity_id: str,
        descriptor: str,
        image: Optional[np.ndarray] = None,
        bbox: Optional[np.ndarray] = None,
        full_image: Optional[np.ndarray] = None,
    ) -> tuple[Optional[np.ndarray], Optional[np.ndarray]]:
        """
        Compute and cache embeddings for an entity.
        
        Args:
            entity_id: Entity ID
            descriptor: Entity text descriptor
            image: Pre-cropped entity image (if available)
            bbox: Bounding box in full image
            full_image: Full frame image (used with bbox to crop)
            
        Returns:
            Tuple of (visual_embedding, text_embedding)
        """
        visual_emb = None
        text_emb = None
        
        # Get or compute visual embedding
        if entity_id in self.entity_visual_embeddings:
            visual_emb = self.entity_visual_embeddings[entity_id]
        else:
            # Get entity image
            entity_image = image
            if entity_image is None and full_image is not None and bbox is not None:
                entity_image = crop_entity_from_image(full_image, bbox)
            
            if entity_image is not None:
                # Store cropped image
                self.entity_images[entity_id] = entity_image
                
                # Save to disk if directory configured
                if self.images_dir:
                    img_path = self.images_dir / f"{entity_id}.png"
                    try:
                        from PIL import Image as PILImage
                        PILImage.fromarray(entity_image).save(img_path)
                        self.entity_image_paths[entity_id] = img_path
                    except Exception as e:
                        print(f"Warning: Failed to save entity image: {e}")
                
                # Compute CLIP embedding
                visual_emb = compute_clip_embedding(entity_image)
                if visual_emb is not None:
                    self.entity_visual_embeddings[entity_id] = visual_emb
        
        # Get or compute text embedding
        if entity_id in self.entity_text_embeddings:
            text_emb = self.entity_text_embeddings[entity_id]
        else:
            text_emb = compute_clip_text_embedding(descriptor)
            if text_emb is not None:
                self.entity_text_embeddings[entity_id] = text_emb
        
        return visual_emb, text_emb
    
    def find_matching_entity(
        self,
        new_entity_id: str,
        new_descriptor: str,
        new_entity_type: str,
        existing_roster: list[dict[str, Any]],
        new_image: Optional[np.ndarray] = None,
        new_bbox: Optional[np.ndarray] = None,
        full_image: Optional[np.ndarray] = None,
    ) -> tuple[Optional[str], float]:
        """
        Find if a new entity matches an existing entity.
        
        Args:
            new_entity_id: ID of new entity
            new_descriptor: Text descriptor of new entity
            new_entity_type: Type of new entity (person, object, etc.)
            existing_roster: List of existing entity dicts with 'id', 'descriptor', 'type'
            new_image: Pre-cropped image of new entity
            new_bbox: Bounding box in full image
            full_image: Full frame image
            
        Returns:
            Tuple of (matching_entity_id, similarity_score) or (None, 0.0)
        """
        if not existing_roster:
            return None, 0.0
        
        # Compute embeddings for new entity
        new_visual_emb, new_text_emb = self.compute_and_cache_embedding(
            entity_id=new_entity_id,
            descriptor=new_descriptor,
            image=new_image,
            bbox=new_bbox,
            full_image=full_image,
        )
        
        # If no embeddings available, fall back to text-only matching
        if new_visual_emb is None and new_text_emb is None:
            return self._find_match_text_only(new_descriptor, new_entity_type, existing_roster)
        
        best_match_id = None
        best_score = 0.0
        min_threshold = min(self.visual_threshold, self.text_threshold) * 0.9
        
        for existing in existing_roster:
            if not isinstance(existing, dict):
                continue
            
            existing_id = existing.get("id")
            existing_type = existing.get("type", existing.get("entity_type", ""))
            existing_desc = existing.get("descriptor", "")
            
            if not existing_id:
                continue
            
            # Type must match (if types are specified)
            if existing_type and new_entity_type and existing_type != new_entity_type:
                continue
            
            # Get existing embeddings
            existing_visual_emb = self.entity_visual_embeddings.get(existing_id)
            existing_text_emb = self.entity_text_embeddings.get(existing_id)
            
            # Compute text embedding for existing if not cached
            if existing_text_emb is None and existing_desc:
                existing_text_emb = compute_clip_text_embedding(existing_desc)
                if existing_text_emb is not None:
                    self.entity_text_embeddings[existing_id] = existing_text_emb
            
            # Compute similarity scores
            visual_score = 0.0
            if new_visual_emb is not None and existing_visual_emb is not None:
                visual_score = float(np.dot(new_visual_emb, existing_visual_emb))
            
            text_score = 0.0
            if new_text_emb is not None and existing_text_emb is not None:
                text_score = float(np.dot(new_text_emb, existing_text_emb))
            
            # Compute combined score
            if new_visual_emb is not None and existing_visual_emb is not None:
                combined_score = (
                    self.visual_weight * visual_score +
                    self.text_weight * text_score
                )
            else:
                # Only text available
                combined_score = text_score
            
            # Check if this is a good match
            visual_available = (new_visual_emb is not None and existing_visual_emb is not None)
            visual_ok = not visual_available or visual_score >= self.visual_threshold
            
            # Detect ambiguous cases
            is_ambiguous = (
                combined_score >= min_threshold * 0.8 and
                combined_score < min_threshold and
                visual_available and
                visual_score < self.visual_threshold and
                visual_score > self.visual_threshold * 0.7
            )
            
            if combined_score >= min_threshold and visual_ok:
                if combined_score > best_score:
                    best_score = combined_score
                    best_match_id = existing_id
            elif is_ambiguous and self.use_vision_model and self.vlm_query_fn:
                # Use VLM to resolve ambiguous case
                vision_match = self._check_with_vision_model(
                    new_entity_id, new_descriptor,
                    existing_id, existing_desc
                )
                if vision_match:
                    if combined_score > best_score:
                        best_score = max(combined_score, min_threshold)
                        best_match_id = existing_id
        
        if best_match_id is not None and best_score >= min_threshold:
            return best_match_id, best_score
        
        return None, 0.0
    
    def _check_with_vision_model(
        self,
        new_id: str,
        new_desc: str,
        existing_id: str,
        existing_desc: str,
    ) -> bool:
        """Use VLM to determine if two entities are the same."""
        if not self.vlm_query_fn:
            return False
        
        new_image = self.entity_images.get(new_id)
        existing_image = self.entity_images.get(existing_id)
        
        if new_image is None or existing_image is None:
            return False
        
        # Create side-by-side comparison image
        h1, w1 = new_image.shape[:2]
        h2, w2 = existing_image.shape[:2]
        
        # Resize to same height
        target_h = max(h1, h2, 200)
        if h1 != target_h:
            scale = target_h / h1
            new_w = int(w1 * scale)
            try:
                import cv2
                new_image = cv2.resize(new_image, (new_w, target_h))
            except ImportError:
                pass
        
        if h2 != target_h:
            scale = target_h / h2
            exist_w = int(w2 * scale)
            try:
                import cv2
                existing_image = cv2.resize(existing_image, (exist_w, target_h))
            except ImportError:
                pass
        
        # Concatenate images horizontally with separator
        h1, w1 = new_image.shape[:2]
        h2, w2 = existing_image.shape[:2]
        sep_width = 10
        combined = np.zeros((max(h1, h2), w1 + sep_width + w2, 3), dtype=np.uint8)
        combined[:h1, :w1] = new_image
        combined[:, w1:w1+sep_width] = 128  # Gray separator
        combined[:h2, w1+sep_width:] = existing_image
        
        prompt = f"""Look at this image showing two entities side by side (separated by gray bar).

Left entity: "{new_desc}"
Right entity: "{existing_desc}"

Are these the SAME entity (same object/person seen at different times)?

Consider:
- For people: facial features, body shape, distinctive clothing
- For objects: color, shape, size, distinctive features
- Similar category is NOT enough - they must be the exact same individual entity

Answer in JSON format:
{{"same_entity": true/false, "confidence": 0.0-1.0, "reasoning": "brief explanation"}}
"""
        
        try:
            response = self.vlm_query_fn(combined, prompt)
            
            # Parse JSON from response
            import re
            json_match = re.search(r'\{[^}]+\}', response)
            if json_match:
                result = json.loads(json_match.group())
                same = result.get("same_entity", False)
                confidence = result.get("confidence", 0.0)
                return same and confidence >= 0.75
        except Exception as e:
            print(f"Warning: VLM comparison failed: {e}")
        
        return False
    
    def _find_match_text_only(
        self,
        new_descriptor: str,
        new_type: str,
        existing_roster: list[dict[str, Any]],
    ) -> tuple[Optional[str], float]:
        """Fallback text-only matching using word overlap."""
        if not new_descriptor:
            return None, 0.0
        
        new_words = set(new_descriptor.lower().split())
        best_match_id = None
        best_score = 0.0
        
        for existing in existing_roster:
            if not isinstance(existing, dict):
                continue
            
            existing_id = existing.get("id")
            existing_type = existing.get("type", existing.get("entity_type", ""))
            existing_desc = existing.get("descriptor", "").lower()
            
            if existing_type and new_type and existing_type != new_type:
                continue
            
            if not existing_desc:
                continue
            
            existing_words = set(existing_desc.split())
            
            # Jaccard similarity
            intersection = len(existing_words & new_words)
            union = len(existing_words | new_words)
            similarity = intersection / union if union > 0 else 0.0
            
            if similarity > best_score and similarity >= 0.5:
                best_score = similarity
                best_match_id = existing_id
        
        return best_match_id, best_score
    
    def load_embeddings_from_db(self, db) -> None:
        """
        Load cached embeddings from EntityGraphDB.
        
        Args:
            db: EntityGraphDB instance
        """
        if db is None:
            return
        
        try:
            entities = db.get_all_entities()
            for entity in entities:
                entity_id = entity.get("entity_id")
                if not entity_id:
                    continue
                
                metadata = entity.get("metadata") or {}
                
                # Load visual embedding
                if "clip_embedding" in metadata:
                    emb_data = metadata["clip_embedding"]
                    if isinstance(emb_data, list):
                        self.entity_visual_embeddings[entity_id] = np.array(emb_data, dtype=np.float32)
                
                # Load image path
                if "image_path" in metadata:
                    img_path = Path(metadata["image_path"])
                    if img_path.exists():
                        self.entity_image_paths[entity_id] = img_path
                        # Load image if needed
                        try:
                            from PIL import Image as PILImage
                            self.entity_images[entity_id] = np.array(PILImage.open(img_path))
                        except Exception:
                            pass
        except Exception as e:
            print(f"Warning: Failed to load embeddings from DB: {e}")
    
    def get_embedding_for_storage(self, entity_id: str) -> Optional[list]:
        """Get embedding as list for JSON storage in database."""
        emb = self.entity_visual_embeddings.get(entity_id)
        if emb is not None:
            return emb.tolist()
        return None
    
    def get_image_path(self, entity_id: str) -> Optional[str]:
        """Get stored image path for entity."""
        path = self.entity_image_paths.get(entity_id)
        return str(path) if path else None

