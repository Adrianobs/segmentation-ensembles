"""Shared IoU calculation and matching utilities for instance ensembles."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np

try:
    from scipy.optimize import linear_sum_assignment
except ImportError:  # pragma: no cover - fallback when scipy is absent
    linear_sum_assignment = None  # type: ignore[assignment]


@dataclass
class CandidateInstance:
    """A single detected instance produced by one expert model."""

    model_id: str
    box: np.ndarray
    label: int
    score: float
    mask: np.ndarray


@dataclass
class InstanceCluster:
    """Group of matched candidate instances across experts."""

    instances: list[CandidateInstance] = field(default_factory=list)
    mean_iou: float = 1.0


def box_iou(box_a: np.ndarray | list[float], box_b: np.ndarray | list[float]) -> float:
    """Compute IoU between two axis-aligned boxes in [x1, y1, x2, y2] format."""
    a = np.asarray(box_a, dtype=np.float64)
    b = np.asarray(box_b, dtype=np.float64)
    x1 = max(a[0], b[0])
    y1 = max(a[1], b[1])
    x2 = min(a[2], b[2])
    y2 = min(a[3], b[3])
    inter = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    area_a = max(0.0, a[2] - a[0]) * max(0.0, a[3] - a[1])
    area_b = max(0.0, b[2] - b[0]) * max(0.0, b[3] - b[1])
    union = area_a + area_b - inter
    if union <= 0.0:
        return 0.0
    return float(inter / union)


def mask_iou(
    mask_a: np.ndarray,
    mask_b: np.ndarray,
    threshold: float = 0.5,
) -> float:
    """Compute IoU between two soft or binary masks."""
    a = np.asarray(mask_a, dtype=np.float32)
    b = np.asarray(mask_b, dtype=np.float32)
    if a.shape != b.shape:
        raise ValueError(f"Mask shape mismatch: {a.shape} vs {b.shape}")
    ba = a >= threshold
    bb = b >= threshold
    inter = float(np.logical_and(ba, bb).sum())
    union = float(np.logical_or(ba, bb).sum())
    if union <= 0.0:
        return 0.0
    return float(inter / union)


def pairwise_iou_matrix(
    items_a: list[CandidateInstance],
    items_b: list[CandidateInstance],
    use_mask: bool = True,
    mask_threshold: float = 0.5,
) -> np.ndarray:
    """Compute pairwise IoU matrix between two lists of CandidateInstance."""
    mat = np.zeros((len(items_a), len(items_b)), dtype=np.float64)
    for i, ia in enumerate(items_a):
        for j, ib in enumerate(items_b):
            if ia.label != ib.label:
                continue
            if use_mask and ia.mask.size > 0 and ib.mask.size > 0 and ia.mask.shape == ib.mask.shape:
                mat[i, j] = mask_iou(ia.mask, ib.mask, threshold=mask_threshold)
            else:
                mat[i, j] = box_iou(ia.box, ib.box)
    return mat


def match_instances(
    iou_matrix: np.ndarray,
    iou_threshold: float = 0.5,
    algorithm: str = "hungarian",
) -> list[tuple[int, int, float]]:
    """Match rows to columns given an IoU matrix using greedy or Hungarian algorithm."""
    if iou_matrix.size == 0:
        return []
    n_rows, n_cols = iou_matrix.shape
    matches: list[tuple[int, int, float]] = []

    if algorithm == "hungarian" and linear_sum_assignment is not None:
        row_ind, col_ind = linear_sum_assignment(-iou_matrix)
        for r, c in zip(row_ind, col_ind):
            score = float(iou_matrix[r, c])
            if score >= iou_threshold:
                matches.append((int(r), int(c), score))
        return matches

    if algorithm not in ("greedy", "hungarian"):
        raise ValueError(f"Unsupported matching algorithm: {algorithm!r}. Use 'greedy' or 'hungarian'.")

    # Greedy matching (also used as fallback when scipy is unavailable)
    used_rows: set[int] = set()
    used_cols: set[int] = set()
    flat_order = np.argsort(-iou_matrix.ravel())
    for idx in flat_order:
        r = int(idx // n_cols)
        c = int(idx % n_cols)
        if r in used_rows or c in used_cols:
            continue
        score = float(iou_matrix[r, c])
        if score < iou_threshold:
            break
        used_rows.add(r)
        used_cols.add(c)
        matches.append((r, c, score))
    return matches


def normalize_model_preds(
    model_preds: dict[str, dict[str, Any]],
) -> tuple[str, dict[str, list[CandidateInstance]]]:
    """Convert raw model prediction dicts into CandidateInstance lists per model."""
    image_id = "unknown"
    by_model: dict[str, list[CandidateInstance]] = {}
    for model_id, pred in model_preds.items():
        if image_id == "unknown" and "image_id" in pred:
            image_id = str(pred["image_id"])
        boxes = pred.get("boxes", [])
        labels = pred.get("labels", [])
        scores = pred.get("scores", [])
        masks = pred.get("masks", [])
        n = len(boxes)
        if not (len(labels) == n and len(scores) == n and len(masks) == n):
            raise ValueError(f"Misaligned fields for model {model_id!r}.")
        items: list[CandidateInstance] = []
        for i in range(n):
            score = float(np.clip(float(scores[i]), 0.0, 1.0))
            mask = np.clip(np.asarray(masks[i], dtype=np.float32), 0.0, 1.0)
            items.append(
                CandidateInstance(
                    model_id=str(model_id),
                    box=np.asarray(boxes[i], dtype=np.float32),
                    label=int(labels[i]),
                    score=score,
                    mask=mask,
                )
            )
        by_model[str(model_id)] = items
    return image_id, by_model


def cluster_predictions(
    by_model: dict[str, list[CandidateInstance]],
    iou_threshold: float = 0.5,
    algorithm: str = "hungarian",
    use_mask: bool = True,
) -> list[InstanceCluster]:
    """Group instances from multiple experts into matched clusters."""
    clusters: list[InstanceCluster] = []
    cluster_reps: list[CandidateInstance] = []

    for model_id in sorted(by_model):
        candidates = by_model[model_id]
        if not candidates:
            continue
        if not cluster_reps:
            for c in candidates:
                clusters.append(InstanceCluster(instances=[c], mean_iou=1.0))
                cluster_reps.append(c)
            continue

        iou_mat = pairwise_iou_matrix(cluster_reps, candidates, use_mask=use_mask)
        matched = match_instances(iou_mat, iou_threshold=iou_threshold, algorithm=algorithm)
        matched_cand_indices: set[int] = set()

        for cluster_idx, cand_idx, iou_val in matched:
            matched_cand_indices.add(cand_idx)
            cl = clusters[cluster_idx]
            prev_n = len(cl.instances)
            cl.instances.append(candidates[cand_idx])
            if prev_n == 1:
                cl.mean_iou = float(iou_val)
            else:
                cl.mean_iou = float((cl.mean_iou * (prev_n - 1) + iou_val) / prev_n)

        for cand_idx, c in enumerate(candidates):
            if cand_idx not in matched_cand_indices:
                clusters.append(InstanceCluster(instances=[c], mean_iou=1.0))
                cluster_reps.append(c)

    return clusters
