"""Unit tests for IoU calculation and greedy/Hungarian instance matching."""

from __future__ import annotations

import numpy as np

from src.instance.ensembles.matching import (
    box_iou,
    cluster_predictions,
    mask_iou,
    match_instances,
    normalize_model_preds,
)


def _make_rect_mask(h: int, w: int, y1: int, y2: int, x1: int, x2: int, val: float = 0.9) -> np.ndarray:
    m = np.zeros((h, w), dtype=np.float32)
    m[y1:y2, x1:x2] = val
    return m


def test_box_iou_and_mask_iou() -> None:
    assert box_iou([0, 0, 10, 10], [0, 0, 10, 10]) == 1.0
    assert box_iou([0, 0, 10, 10], [20, 20, 30, 30]) == 0.0
    assert 0.0 < box_iou([0, 0, 10, 10], [5, 0, 15, 10]) < 1.0

    m1 = _make_rect_mask(16, 16, 2, 10, 2, 10)
    m2 = _make_rect_mask(16, 16, 2, 10, 2, 10)
    m3 = _make_rect_mask(16, 16, 10, 16, 10, 16)
    assert mask_iou(m1, m2) == 1.0
    assert mask_iou(m1, m3) == 0.0


def test_match_instances_greedy_and_hungarian() -> None:
    iou_mat = np.array(
        [
            [0.9, 0.2],
            [0.1, 0.8],
        ],
        dtype=np.float64,
    )
    greedy = match_instances(iou_mat, iou_threshold=0.5, algorithm="greedy")
    hungarian = match_instances(iou_mat, iou_threshold=0.5, algorithm="hungarian")
    assert sorted((r, c) for r, c, _ in greedy) == [(0, 0), (1, 1)]
    assert sorted((r, c) for r, c, _ in hungarian) == [(0, 0), (1, 1)]


def test_cluster_predictions_merges_overlapping_experts() -> None:
    m1 = _make_rect_mask(16, 16, 2, 10, 2, 10, 0.9)
    m2 = _make_rect_mask(16, 16, 2, 10, 3, 11, 0.85)
    raw = {
        "m_a": {"image_id": "img1", "boxes": [[2, 2, 10, 10]], "labels": [1], "scores": [0.9], "masks": [m1]},
        "m_b": {"image_id": "img1", "boxes": [[3, 2, 11, 10]], "labels": [1], "scores": [0.8], "masks": [m2]},
    }
    image_id, by_model = normalize_model_preds(raw)
    assert image_id == "img1"
    clusters = cluster_predictions(by_model, iou_threshold=0.5, algorithm="hungarian")
    assert len(clusters) == 1
    assert len(clusters[0].instances) == 2
    assert 0.5 <= clusters[0].mean_iou <= 1.0
