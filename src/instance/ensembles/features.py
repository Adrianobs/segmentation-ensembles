"""Tabular feature extractor for candidate instance clusters."""

from __future__ import annotations

import numpy as np

from .matching import InstanceCluster


def compute_boundary_band(mask: np.ndarray, width: int = 3) -> np.ndarray:
    """Compute a boolean boundary band around a soft/binary mask using pure NumPy."""
    binary = np.asarray(mask, dtype=np.float32) >= 0.5
    if width <= 0 or not np.any(binary):
        return np.zeros_like(binary, dtype=bool)
    padded = np.pad(binary, pad_width=width, mode="constant", constant_values=False)
    h, w = binary.shape
    eroded = np.ones_like(binary, dtype=bool)
    dilated = np.zeros_like(binary, dtype=bool)
    for dy in range(-width, width + 1):
        for dx in range(-width, width + 1):
            window = padded[width + dy : width + dy + h, width + dx : width + dx + w]
            eroded &= window
            dilated |= window
    return dilated & (~eroded)


def mask_entropy(soft_mask: np.ndarray, eps: float = 1e-6) -> float:
    """Compute mean binary entropy of a soft probability mask in [0, 1]."""
    p = np.clip(np.asarray(soft_mask, dtype=np.float32), eps, 1.0 - eps)
    ent = -(p * np.log(p) + (1.0 - p) * np.log(1.0 - p))
    return float(np.mean(ent))


def extract_cluster_features(
    cluster: InstanceCluster,
    expert_ids: list[str],
    boundary_width: int = 3,
) -> dict[str, float]:
    """Extract standardized tabular features for a candidate InstanceCluster."""
    n_experts = max(len(expert_ids), 1)
    score_by_model = {m: 0.0 for m in expert_ids}
    for inst in cluster.instances:
        score_by_model[inst.model_id] = max(score_by_model.get(inst.model_id, 0.0), float(inst.score))

    scores = np.array([inst.score for inst in cluster.instances], dtype=np.float32)
    boxes = np.stack([inst.box for inst in cluster.instances], axis=0)
    mean_box = np.mean(boxes, axis=0)
    box_w = max(0.0, float(mean_box[2] - mean_box[0]))
    box_h = max(0.0, float(mean_box[3] - mean_box[1]))
    aspect_ratio = float(box_w / box_h) if box_h > 0.0 else 0.0

    masks = np.stack([inst.mask for inst in cluster.instances], axis=0)
    mean_mask = np.clip(np.mean(masks, axis=0), 0.0, 1.0)
    area = float(np.sum(mean_mask >= 0.5))
    ent = mask_entropy(mean_mask)

    band = compute_boundary_band(mean_mask, width=boundary_width)
    if np.any(band):
        boundary_conf = float(np.mean(np.maximum(mean_mask[band], 1.0 - mean_mask[band])))
    else:
        boundary_conf = 0.0

    n_votes = float(len(cluster.instances))
    features: dict[str, float] = {
        "n_votes": n_votes,
        "vote_fraction": float(n_votes / n_experts),
        "mean_score": float(np.mean(scores)),
        "max_score": float(np.max(scores)),
        "std_score": float(np.std(scores)),
        "mean_iou": float(cluster.mean_iou),
        "area": area,
        "aspect_ratio": aspect_ratio,
        "mask_entropy": ent,
        "boundary_confidence": boundary_conf,
    }
    for idx, model_id in enumerate(expert_ids):
        features[f"score_expert_{idx}"] = float(score_by_model[model_id])
    return features


def features_to_vector(
    features: dict[str, float],
    feature_names: list[str] | None = None,
) -> tuple[np.ndarray, list[str]]:
    """Convert feature dict to a deterministic float32 1D vector."""
    names = sorted(features.keys()) if feature_names is None else list(feature_names)
    vec = np.array([float(features.get(k, 0.0)) for k in names], dtype=np.float32)
    return vec, names
