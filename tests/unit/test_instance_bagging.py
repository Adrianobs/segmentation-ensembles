"""Unit tests for the 3 bagging instance ensemble strategies."""

from __future__ import annotations

import numpy as np

from src.instance.ensembles import build_instance_ensemble


def _synthetic_scene() -> tuple[dict[str, dict], dict]:
    m_gt = np.zeros((16, 16), dtype=np.float32)
    m_gt[3:11, 3:11] = 1.0
    m_a = np.zeros((16, 16), dtype=np.float32)
    m_a[3:11, 3:11] = 0.92
    m_b = np.zeros((16, 16), dtype=np.float32)
    m_b[3:11, 4:12] = 0.75

    model_preds = {
        "exp_a": {
            "image_id": "img_1",
            "boxes": [[3, 3, 11, 11]],
            "labels": [1],
            "scores": [0.9],
            "masks": [m_a],
        },
        "exp_b": {
            "image_id": "img_1",
            "boxes": [[4, 3, 12, 11]],
            "labels": [1],
            "scores": [0.7],
            "masks": [m_b],
        },
    }
    gt = {
        "image_id": "img_1",
        "boxes": [[3, 3, 11, 11]],
        "labels": [1],
        "masks": [m_gt],
    }
    return model_preds, gt


def test_bagging_baseline_mean() -> None:
    model_preds, _ = _synthetic_scene()
    strategy = build_instance_ensemble("instance_baseline_mean", iou_threshold=0.5, min_votes=1)
    out = strategy.predict(model_preds)
    assert out["image_id"] == "img_1"
    assert len(out["boxes"]) == 1
    assert 0.0 <= out["scores"][0] <= 1.0
    assert out["masks"][0].dtype == np.float32
    assert float(out["masks"][0].min()) >= 0.0
    assert float(out["masks"][0].max()) <= 1.0


def test_bagging_softmax_gate() -> None:
    model_preds, gt = _synthetic_scene()
    strategy = build_instance_ensemble("instance_softmax_gate", iou_threshold=0.5, min_votes=1)
    strategy.fit([model_preds], [gt])
    out = strategy.predict(model_preds)
    assert out["metadata"]["is_fitted"] is True
    assert len(out["boxes"]) == 1
    assert 0.0 <= out["scores"][0] <= 1.0
    assert out["masks"][0].shape == (16, 16)


def test_bagging_boundary_aware_fusion() -> None:
    model_preds, gt = _synthetic_scene()
    strategy = build_instance_ensemble(
        "instance_boundary_aware_fusion",
        iou_threshold=0.5,
        boundary_width=2,
    )
    strategy.fit([model_preds], [gt])
    out = strategy.predict(model_preds)
    assert out["metadata"]["is_fitted"] is True
    assert len(out["boxes"]) == 1
    assert 0.0 <= out["scores"][0] <= 1.0
    assert out["masks"][0].dtype == np.float32
