"""Unit tests for semantic and instance ensemble registries."""

from __future__ import annotations

import numpy as np
import pytest

from src.instance.ensembles import (
    InstancePrediction,
    get_instance_ensemble,
    list_instance_ensembles,
)
from src.semantic.ensembles import (
    compute_uncertainty_maps,
    fuse_probabilities,
    list_semantic_ensembles,
)


def test_semantic_ensemble_registry_contains_defaults() -> None:
    methods = list_semantic_ensembles()
    for expected in ("uniform", "adaptive_image", "adaptive_region", "adaptive_pixel"):
        assert expected in methods


@pytest.mark.parametrize("method", ["uniform", "adaptive_image", "adaptive_region", "adaptive_pixel"])
def test_semantic_fusion_preserves_shape_and_range(method: str) -> None:
    rng = np.random.default_rng(42)
    probs = rng.random((3, 16, 16), dtype=np.float32)
    fused = fuse_probabilities(probs, method=method)
    assert fused.shape == (16, 16)
    assert float(np.min(fused)) >= 0.0
    assert float(np.max(fused)) <= 1.0


def test_uncertainty_maps_keys_and_shape() -> None:
    probs = np.full((3, 8, 8), 0.5, dtype=np.float32)
    unc = compute_uncertainty_maps(probs)
    for key in (
        "predictive_entropy",
        "expected_entropy",
        "mutual_information",
        "variance",
        "disagreement",
        "variation_ratio",
    ):
        assert key in unc
        assert unc[key].shape == (8, 8)


def test_instance_ensemble_noop_stub() -> None:
    assert "noop" in list_instance_ensembles()
    pred1 = InstancePrediction(
        image_id="img_001",
        model_id="maskrcnn_a",
        boxes=[[0.0, 0.0, 10.0, 10.0]],
        labels=[1],
        scores=[0.9],
        masks=["masks/img_001_0.png"],
    )
    pred2 = InstancePrediction(
        image_id="img_001",
        model_id="maskrcnn_b",
        boxes=[[1.0, 1.0, 11.0, 11.0]],
        labels=[1],
        scores=[0.8],
        masks=["masks/img_001_1.png"],
    )
    strategy = get_instance_ensemble("noop")
    out = strategy.fuse([pred1, pred2])
    assert out.image_id == "img_001"
    assert out.model_id == "ensemble:noop"
    assert out.boxes == pred1.boxes
    assert out.metadata["source_models"] == ["maskrcnn_a", "maskrcnn_b"]


def test_instance_prediction_validation_error() -> None:
    bad = InstancePrediction(
        image_id="img_001",
        model_id="m1",
        boxes=[[0.0, 0.0, 5.0, 5.0]],
        labels=[1, 1],
        scores=[0.9],
        masks=["m.png"],
    )
    with pytest.raises(ValueError):
        bad.validate()
