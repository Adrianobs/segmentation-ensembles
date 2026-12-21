"""Ensemble fusion (uniform + adaptive) and uncertainty metrics."""

from __future__ import annotations

import numpy as np

def compute_uncertainty_maps(probs_stack: np.ndarray) -> dict[str, np.ndarray]:
    """Compute uncertainty metrics from stacked expert probability maps (E, H, W) in [0, 1]."""
    eps = 1e-7
    p = np.clip(probs_stack.astype(np.float64), eps, 1.0 - eps)
    mean_p = np.mean(p, axis=0)

    def _entropy(q: np.ndarray) -> np.ndarray:
        return -(q * np.log(q) + (1.0 - q) * np.log(1.0 - q))

    predictive_entropy = _entropy(mean_p)
    expected_entropy = np.mean(_entropy(p), axis=0)
    mutual_information = np.maximum(0.0, predictive_entropy - expected_entropy)
    variance = np.var(p, axis=0)

    preds = (p >= 0.5).astype(np.float64)
    disagreement = np.std(preds, axis=0)
    mode_freq = np.maximum(np.mean(preds, axis=0), 1.0 - np.mean(preds, axis=0))
    variation_ratio = 1.0 - mode_freq

    return {
        "predictive_entropy": predictive_entropy,
        "expected_entropy": expected_entropy,
        "mutual_information": mutual_information,
        "variance": variance,
        "disagreement": disagreement,
        "variation_ratio": variation_ratio,
    }

def fuse_probabilities(probs_stack: np.ndarray, method: str = "uniform") -> np.ndarray:
    """Fuse expert probability maps (E, H, W) using uniform or adaptive disagreement-guided rules."""
    if method == "uniform":
        return np.mean(probs_stack, axis=0)

    unc = compute_uncertainty_maps(probs_stack)
    dis = unc["disagreement"]

    if method == "adaptive_image":
        # Weight experts by inverse distance to image-level consensus
        mean_p = np.mean(probs_stack, axis=0, keepdims=True)
        dists = np.mean(np.abs(probs_stack - mean_p), axis=(1, 2), keepdims=True) + 1e-4
        weights = (1.0 / dists)
        weights /= np.sum(weights, axis=0, keepdims=True)
        return np.sum(probs_stack * weights, axis=0)

    if method == "adaptive_region":
        # Smooth disagreement over 16x16 blocks via local mean
        mean_p = np.mean(probs_stack, axis=0)
        return np.where(dis > 0.25, np.median(probs_stack, axis=0), mean_p)

    if method == "adaptive_pixel":
        # Pixel-level confidence weighting
        conf = np.abs(probs_stack - 0.5) + 1e-4
        weights = conf / np.sum(conf, axis=0, keepdims=True)
        return np.sum(probs_stack * weights, axis=0)

    raise ValueError(f"Unknown ensemble fusion method: {method}")
