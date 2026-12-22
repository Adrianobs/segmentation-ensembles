"""Unit tests for tabular cluster feature extraction."""

from __future__ import annotations

import numpy as np

from src.instance.ensembles.features import (
    compute_boundary_band,
    extract_cluster_features,
    features_to_vector,
    mask_entropy,
)
from src.instance.ensembles.matching import CandidateInstance, InstanceCluster


def test_compute_boundary_band_and_entropy() -> None:
    mask = np.zeros((16, 16), dtype=np.float32)
    mask[4:12, 4:12] = 0.95
    band = compute_boundary_band(mask, width=1)
    assert band.dtype == bool
    assert np.any(band)
    assert not band[8, 8]  # interior pixel is not on boundary

    low_ent = mask_entropy(np.full((8, 8), 0.99, dtype=np.float32))
    high_ent = mask_entropy(np.full((8, 8), 0.5, dtype=np.float32))
    assert high_ent > low_ent


def test_extract_cluster_features_and_vector() -> None:
    m1 = np.zeros((16, 16), dtype=np.float32)
    m1[4:12, 4:12] = 0.9
    m2 = np.zeros((16, 16), dtype=np.float32)
    m2[4:12, 4:12] = 0.8

    cl = InstanceCluster(
        instances=[
            CandidateInstance("e0", np.array([4, 4, 12, 12], dtype=np.float32), 1, 0.9, m1),
            CandidateInstance("e1", np.array([4, 4, 12, 12], dtype=np.float32), 1, 0.7, m2),
        ],
        mean_iou=0.95,
    )
    feats = extract_cluster_features(cl, expert_ids=["e0", "e1"], boundary_width=2)
    assert feats["n_votes"] == 2.0
    assert feats["vote_fraction"] == 1.0
    assert feats["mean_iou"] == 0.95
    assert feats["area"] == 64.0
    assert feats["score_expert_0"] == 0.9
    assert feats["score_expert_1"] == 0.7

    vec, names = features_to_vector(feats)
    assert vec.dtype == np.float32
    assert len(vec) == len(names)
