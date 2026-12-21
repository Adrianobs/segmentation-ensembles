"""Visualization utilities (Agg backend): colored instance masks, 3-panel overlays, and error/improvement maps."""

from __future__ import annotations

from pathlib import Path
from typing import Optional

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from .io_utils import ensure_dir

def create_colored_mask(instance_mask: np.ndarray, seed: int = 42) -> np.ndarray:
    """Assign a deterministic distinct RGB color to each instance ID > 0."""
    h, w = instance_mask.shape
    colored = np.zeros((h, w, 3), dtype=np.uint8)
    ids = np.unique(instance_mask)
    ids = ids[ids > 0]
    rng = np.random.default_rng(seed)
    for oid in ids:
        color = rng.integers(50, 255, size=3, dtype=np.uint8)
        colored[instance_mask == oid] = color
    return colored

def make_overlay(
    rgb: np.ndarray,
    gt_mask: np.ndarray,
    pred_mask: np.ndarray,
    out_path: str | Path,
    title: str = "",
) -> Path:
    """Save a 3-panel montage (Original | GT Colored | Pred Colored) at original resolution."""
    ensure_dir(Path(out_path).parent)
    gt_col = create_colored_mask(gt_mask) if gt_mask.max() > 1 else np.stack([gt_mask * 255] * 3, axis=-1)
    pred_col = create_colored_mask(pred_mask) if pred_mask.max() > 1 else np.stack([pred_mask * 255] * 3, axis=-1)

    fig, axes = plt.subplots(1, 3, figsize=(15, 5))
    axes[0].imshow(rgb)
    axes[0].set_title("Original")
    axes[1].imshow(gt_col)
    axes[1].set_title("Ground Truth")
    axes[2].imshow(pred_col)
    axes[2].set_title("Prediction")
    for ax in axes:
        ax.axis("off")
    if title:
        fig.suptitle(title)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return Path(out_path)

def colored_improvement(
    gt_bin: np.ndarray,
    base_bin: np.ndarray,
    ens_bin: np.ndarray,
) -> np.ndarray:
    """Create RGB map showing ensemble pixel-level improvement over baseline:
    Green = fixed FN/FP, Red = new error, White = both correct, Black = both wrong.
    """
    gt = gt_bin.astype(bool)
    base_ok = (base_bin.astype(bool) == gt)
    ens_ok = (ens_bin.astype(bool) == gt)

    h, w = gt.shape
    out = np.zeros((h, w, 3), dtype=np.uint8)
    out[base_ok & ens_ok] = [255, 255, 255]
    out[~base_ok & ens_ok] = [0, 200, 0]     # improved
    out[base_ok & ~ens_ok] = [220, 0, 0]     # degraded
    out[~base_ok & ~ens_ok] = [40, 40, 40]   # both wrong
    return out
