"""Unit tests for meta-boosting scorer and hard-example reweighting."""

from __future__ import annotations

import numpy as np

from src.instance.ensembles import build_instance_ensemble


def _make_mask(y1: int, y2: int, x1: int, x2: int, val: float = 0.9) -> np.ndarray:
    m = np.zeros((16, 16), dtype=np.float32)
    m[y1:y2, x1:x2] = val
    return m


def test_meta_boosting_scorer_fit_and_predict() -> None:
    tp_mask = _make_mask(2, 10, 2, 10, 0.95)
    fp_mask = _make_mask(10, 15, 10, 15, 0.6)
    gt_mask = _make_mask(2, 10, 2, 10, 1.0)

    val_preds = []
    val_gts = []
    for i in range(4):
        val_preds.append(
            {
                "exp_a": {
                    "image_id": f"val_{i}",
                    "boxes": [[2, 2, 10, 10], [10, 10, 15, 15]],
                    "labels": [1, 1],
                    "scores": [0.95, 0.55],
                    "masks": [tp_mask, fp_mask],
                },
                "exp_b": {
                    "image_id": f"val_{i}",
                    "boxes": [[2, 2, 10, 10]],
                    "labels": [1],
                    "scores": [0.9],
                    "masks": [tp_mask],
                },
            }
        )
        val_gts.append({"image_id": f"val_{i}", "masks": [gt_mask]})

    scorer = build_instance_ensemble(
        "instance_meta_boosting_scorer",
        iou_threshold=0.5,
        score_threshold=0.1,
    )
    scorer.fit(val_preds, val_gts)
    assert scorer.is_fitted_ is True

    out = scorer.predict(val_preds[0])
    assert out["metadata"]["is_fitted"] is True
    assert all(0.0 <= s <= 1.0 for s in out["scores"])


def test_hard_example_reweight_emphasizes_errors() -> None:
    gt_mask = _make_mask(2, 10, 2, 10, 1.0)
    easy_pred = {"image_id": "easy", "masks": [_make_mask(2, 10, 2, 10, 0.95)]}
    hard_pred = {"image_id": "hard", "masks": []}  # FN

    reweighter = build_instance_ensemble(
        "instance_hard_example_reweight",
        iou_threshold=0.5,
        reweight_alpha=2.0,
    )
    weights = reweighter.compute_weights(
        [easy_pred, hard_pred],
        [{"image_id": "easy", "masks": [gt_mask]}, {"image_id": "hard", "masks": [gt_mask]}],
    )
    assert set(weights.keys()) == {"easy", "hard"}
    assert weights["hard"] > weights["easy"]
    assert np.isclose(np.mean(list(weights.values())), 1.0)
