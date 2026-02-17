"""Novelty scoring for environment specs.

Uses heuristic comparison of:
- Grid dimensions
- Entity types and counts
- Reward structure
- Termination conditions
- Map layout similarity (improved spatial comparison)
- Spatial complexity metrics
"""

from __future__ import annotations

import hashlib
from collections import Counter
from typing import Any

import numpy as np


# Feature weights for distance calculation
# Higher weight = more important for novelty
FEATURE_WEIGHTS = {
    # High importance: core mechanics
    "has_keys": 2.0,
    "has_hazards": 2.0,
    "has_moving": 2.0,
    "egocentric": 2.0,
    
    # Medium importance: structure
    "num_walls": 1.5,
    "num_doors": 1.5,
    "wall_density": 1.5,
    "key_door_pairs": 1.5,
    
    # Standard importance: basic features
    "width": 1.0,
    "height": 1.0,
    "area": 1.0,
    "num_goals": 1.0,
    "num_keys": 1.0,
    "num_hazards": 1.0,
    "num_obstacles": 1.0,
    "total_entities": 1.0,
    
    # Lower importance: details
    "max_steps": 0.5,
    "has_step_penalty": 0.5,
    "has_collect_reward": 0.5,
    "term_hazard": 0.5,
    "term_obstacle": 0.5,
}


def compute_novelty(spec: dict, archive_specs: list[dict]) -> float:
    """Compute novelty score for a spec against an archive.

    Args:
        spec: The new spec to score.
        archive_specs: List of existing specs in the archive.

    Returns:
        Novelty score in [0, 1] where higher is more novel.
    """
    if not archive_specs:
        return 1.0  # First spec is maximally novel

    # Compute feature vector for new spec with dynamic normalization
    new_features = extract_features(spec, archive_specs)

    # Compute distances to all archive specs
    distances = []
    for archive_spec in archive_specs:
        archive_features = extract_features(archive_spec, archive_specs)
        dist = feature_distance(new_features, archive_features, spec, archive_spec)
        distances.append(dist)

    # Adaptive k based on archive size (scales from 3 to 10)
    k = max(3, min(10, len(distances) // 10))
    k = min(k, len(distances))
    
    sorted_distances = sorted(distances)
    knn_avg = sum(sorted_distances[:k]) / k

    # Normalize to [0, 1] using exponential scaling
    # Adjusted coefficient for better spread
    novelty = 1.0 - np.exp(-1.5 * knn_avg)

    return float(novelty)


def extract_features(spec: dict, archive_specs: list[dict] | None = None) -> dict[str, Any]:
    """Extract feature vector from a spec.

    Args:
        spec: The environment spec.
        archive_specs: Archive specs for dynamic normalization (optional).

    Returns:
        Dictionary of features.
    """
    features = {}

    # Grid dimensions
    width = spec.get("width", 7)
    height = spec.get("height", 7)
    
    # Dynamic normalization for grid size
    if archive_specs:
        max_width = max((s.get("width", 7) for s in archive_specs), default=15)
        max_height = max((s.get("height", 7) for s in archive_specs), default=15)
        max_width = max(max_width, width, 15)  # At least 15
        max_height = max(max_height, height, 15)
    else:
        max_width = max(width, 15)
        max_height = max(height, 15)
    
    features["width"] = width / max_width
    features["height"] = height / max_height
    features["area"] = (width * height) / (max_width * max_height)

    # Entity type counts
    entities = spec.get("entities", [])
    entity_counts = Counter(e.get("type") for e in entities)

    # Dynamic normalization for entity counts
    if archive_specs:
        max_walls = max((sum(1 for e in s.get("entities", []) if e.get("type") == "wall") 
                        for s in archive_specs), default=50)
        max_entities = max((len(s.get("entities", [])) for s in archive_specs), default=50)
    else:
        max_walls = 50
        max_entities = 50
    
    max_walls = max(max_walls, entity_counts.get("wall", 0), 10)
    max_entities = max(max_entities, len(entities), 10)

    features["num_walls"] = entity_counts.get("wall", 0) / max_walls
    features["num_goals"] = entity_counts.get("goal", 0) / 5.0
    features["num_keys"] = entity_counts.get("key", 0) / 5.0
    features["num_doors"] = entity_counts.get("door", 0) / 5.0
    features["num_hazards"] = entity_counts.get("hazard", 0) / 10.0
    features["num_obstacles"] = entity_counts.get("moving_obstacle", 0) / 5.0
    features["total_entities"] = len(entities) / max_entities

    # Binary mechanic features
    features["has_keys"] = 1.0 if entity_counts.get("key", 0) > 0 else 0.0
    features["has_hazards"] = 1.0 if entity_counts.get("hazard", 0) > 0 else 0.0
    features["has_moving"] = 1.0 if entity_counts.get("moving_obstacle", 0) > 0 else 0.0

    # Observation type
    obs_type = spec.get("observation_type", "full_grid")
    features["egocentric"] = 1.0 if obs_type == "egocentric" else 0.0

    # Reward events
    rewards = spec.get("rewards", [])
    reward_events = {r.get("event") for r in rewards}
    features["has_step_penalty"] = 1.0 if "step_penalty" in reward_events else 0.0
    features["has_collect_reward"] = 1.0 if "collect_key" in reward_events else 0.0

    # Termination conditions
    termination = set(spec.get("termination", []))
    features["term_hazard"] = 1.0 if "hit_hazard" in termination else 0.0
    features["term_obstacle"] = 1.0 if "hit_obstacle" in termination else 0.0

    # Max steps (normalized)
    max_steps_norm = 500.0
    if archive_specs:
        max_steps_arch = max((s.get("max_steps", 100) for s in archive_specs), default=500)
        max_steps_norm = max(max_steps_arch, spec.get("max_steps", 100), 100)
    features["max_steps"] = spec.get("max_steps", 100) / max_steps_norm

    # NEW: Spatial complexity features
    num_walls = entity_counts.get("wall", 0)
    grid_area = width * height
    features["wall_density"] = num_walls / max(grid_area, 1)
    
    # Count key-door pairs (keys and doors with matching colors)
    features["key_door_pairs"] = count_key_door_pairs(spec) / 4.0  # Max 4 colors
    
    # Store wall positions for spatial comparison
    features["wall_positions"] = get_wall_positions(spec)

    return features


def get_wall_positions(spec: dict) -> set[tuple[int, int]]:
    """Get set of wall positions from a spec.

    Args:
        spec: The environment spec.

    Returns:
        Set of (x, y) tuples for wall positions.
    """
    entities = spec.get("entities", [])
    walls = set()

    for e in entities:
        if e.get("type") == "wall":
            pos = e.get("position", {})
            walls.add((pos.get("x", 0), pos.get("y", 0)))

    return walls


def count_key_door_pairs(spec: dict) -> int:
    """Count the number of matching key-door color pairs.

    Args:
        spec: The environment spec.

    Returns:
        Number of key-door pairs with matching colors.
    """
    entities = spec.get("entities", [])
    key_colors = set()
    door_colors = set()

    for e in entities:
        etype = e.get("type")
        if etype == "key":
            key_colors.add(e.get("color", ""))
        elif etype == "door":
            door_colors.add(e.get("color", ""))

    # Count matching pairs
    return len(key_colors & door_colors)


def compute_layout_similarity(walls1: set[tuple[int, int]], walls2: set[tuple[int, int]]) -> float:
    """Compute Jaccard similarity between two wall layouts.

    Args:
        walls1: Set of wall positions from first spec.
        walls2: Set of wall positions from second spec.

    Returns:
        Similarity score in [0, 1] where 1 is identical.
    """
    if not walls1 and not walls2:
        return 1.0  # Both empty
    
    intersection = len(walls1 & walls2)
    union = len(walls1 | walls2)
    
    if union == 0:
        return 1.0
    
    return intersection / union


def feature_distance(f1: dict[str, Any], f2: dict[str, Any], 
                     spec1: dict | None = None, spec2: dict | None = None) -> float:
    """Compute weighted distance between two feature vectors.

    Args:
        f1: First feature dict.
        f2: Second feature dict.
        spec1: First spec (optional, for layout comparison).
        spec2: Second spec (optional, for layout comparison).

    Returns:
        Distance value (lower = more similar).
    """
    # Numeric features to compare with weights
    numeric_keys = [
        "width", "height", "area",
        "num_walls", "num_goals", "num_keys", "num_doors",
        "num_hazards", "num_obstacles", "total_entities",
        "has_keys", "has_hazards", "has_moving",
        "egocentric", "has_step_penalty", "has_collect_reward",
        "term_hazard", "term_obstacle", "max_steps",
        "wall_density", "key_door_pairs",
    ]

    # Weighted Euclidean distance for numeric features
    weighted_dist_sum = 0.0
    total_weight = 0.0
    
    for key in numeric_keys:
        if key in f1 and key in f2:
            weight = FEATURE_WEIGHTS.get(key, 1.0)
            v1 = f1.get(key, 0.0)
            v2 = f2.get(key, 0.0)
            weighted_dist_sum += weight * (v1 - v2) ** 2
            total_weight += weight

    if total_weight > 0:
        numeric_dist = np.sqrt(weighted_dist_sum / total_weight)
    else:
        numeric_dist = 0.0

    # Improved layout comparison using Jaccard similarity
    walls1 = f1.get("wall_positions", set())
    walls2 = f2.get("wall_positions", set())
    
    layout_similarity = compute_layout_similarity(walls1, walls2)
    layout_dist = 1.0 - layout_similarity  # Convert similarity to distance

    # Combined distance (60% numeric, 40% spatial layout)
    # Layout is important for environment diversity
    return 0.6 * numeric_dist + 0.4 * layout_dist


def is_near_duplicate(spec: dict, archive_specs: list[dict], threshold: float = 0.1) -> bool:
    """Check if a spec is a near-duplicate of any in the archive.

    Args:
        spec: The new spec to check.
        archive_specs: List of existing specs.
        threshold: Distance threshold for duplicate detection.

    Returns:
        True if the spec is a near-duplicate.
    """
    if not archive_specs:
        return False

    new_features = extract_features(spec, archive_specs)

    for archive_spec in archive_specs:
        archive_features = extract_features(archive_spec, archive_specs)
        dist = feature_distance(new_features, archive_features, spec, archive_spec)
        if dist < threshold:
            return True

    return False


def compute_batch_novelty(specs: list[dict]) -> list[float]:
    """Compute novelty scores for a batch of specs.

    Each spec is scored against all previous specs in the batch.

    Args:
        specs: List of specs to score.

    Returns:
        List of novelty scores.
    """
    novelties = []
    seen = []

    for spec in specs:
        if not seen:
            novelties.append(1.0)
        else:
            novelty = compute_novelty(spec, seen)
            novelties.append(novelty)
        seen.append(spec)

    return novelties


class NoveltyTracker:
    """Tracks novelty across the generation loop with caching."""

    def __init__(self, archive_specs: list[dict] | None = None):
        """Initialize the tracker.

        Args:
            archive_specs: Initial archive specs.
        """
        self.archive_specs = archive_specs or []
        self._feature_cache: dict[int, dict[str, Any]] = {}

    def add_spec(self, spec: dict) -> None:
        """Add a spec to the tracked archive.

        Args:
            spec: The spec to add.
        """
        self.archive_specs.append(spec)
        # Features will be recomputed with new archive stats

    def score(self, spec: dict) -> float:
        """Score a spec's novelty.

        Args:
            spec: The spec to score.

        Returns:
            Novelty score in [0, 1].
        """
        return compute_novelty(spec, self.archive_specs)

    def is_duplicate(self, spec: dict, threshold: float = 0.1) -> bool:
        """Check if a spec is a near-duplicate.

        Args:
            spec: The spec to check.
            threshold: Distance threshold.

        Returns:
            True if near-duplicate.
        """
        return is_near_duplicate(spec, self.archive_specs, threshold)

    def get_most_novel(self, candidates: list[dict], top_k: int = 1) -> list[tuple[dict, float]]:
        """Get the most novel specs from a list of candidates.

        Args:
            candidates: List of candidate specs.
            top_k: Number of top candidates to return.

        Returns:
            List of (spec, novelty_score) tuples, sorted by novelty descending.
        """
        scored = [(spec, self.score(spec)) for spec in candidates]
        scored.sort(key=lambda x: x[1], reverse=True)
        return scored[:top_k]
    
    def get_archive_size(self) -> int:
        """Get the current size of the archive.
        
        Returns:
            Number of specs in archive.
        """
        return len(self.archive_specs)