"""Persistent evaluation module: reads saved predictions and writes CSVs to analises_resultados/."""

from __future__ import annotations

from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd
from tqdm import tqdm

from .datasets import read_binary_mask, read_instance_mask
from .io_utils import atomic_write_csv, ensure_dir, list_images
from .metrics_instance import compute_instance_metrics
from .metrics_semantic import aggregate_semantic_metrics, compute_semantic_metrics

def evaluate_semantic_predictions(
    gt_dir: str | Path,
    pred_dirs: dict[str, str | Path],
    out_dir: str | Path,
    prefix: str = "models",
) -> tuple[Path, Path]:
    """Evaluate semantic binary masks for multiple models/ensembles and persist per-image + summary CSVs."""
    ensure_dir(out_dir)
    gt_files = list_images(gt_dir)
    per_image_rows: list[dict[str, object]] = []
    summary_rows: list[dict[str, object]] = []

    for model_name, pdir in pred_dirs.items():
        pdir_path = Path(pdir)
        model_rows: list[dict[str, float]] = []
        for gt_path in tqdm(gt_files, desc=f"Eval [{model_name}]", unit="img"):
            pred_path = pdir_path / gt_path.name
            if not pred_path.exists():
                candidates = list(pdir_path.glob(f"{gt_path.stem}.*"))
                if not candidates:
                    continue
                pred_path = candidates[0]
            gt = read_binary_mask(gt_path)
            pred = read_binary_mask(pred_path)
            m = compute_semantic_metrics(pred, gt)
            row = {"model": model_name, "image_name": gt_path.name, **m}
            per_image_rows.append(row)
            model_rows.append(m)

        if model_rows:
            agg = aggregate_semantic_metrics(model_rows)
            summary_rows.append({"model": model_name, "n_images": len(model_rows), **agg})

    df_per_img = pd.DataFrame(per_image_rows)
    df_summary = pd.DataFrame(summary_rows)
    p_per = atomic_write_csv(df_per_img, Path(out_dir) / f"metrics_{prefix}_test_per_image.csv")
    p_sum = atomic_write_csv(df_summary, Path(out_dir) / f"metrics_{prefix}_test.csv")
    return p_sum, p_per

def evaluate_instance_predictions(
    gt_dir: str | Path,
    pred_dirs: dict[str, str | Path],
    out_dir: str | Path,
    prefix: str = "instances",
) -> tuple[Path, Path]:
    """Evaluate instance integer masks and persist metrics_{prefix}_test.csv & per_image."""
    ensure_dir(out_dir)
    gt_files = list_images(gt_dir)
    per_image_rows: list[dict[str, object]] = []
    summary_rows: list[dict[str, object]] = []

    for model_name, pdir in pred_dirs.items():
        pdir_path = Path(pdir)
        model_rows: list[dict[str, float]] = []
        for gt_path in tqdm(gt_files, desc=f"Eval [{model_name}]", unit="img"):
            pred_path = pdir_path / gt_path.name
            if not pred_path.exists():
                candidates = list(pdir_path.glob(f"{gt_path.stem}.*"))
                if not candidates:
                    continue
                pred_path = candidates[0]
            gt = read_instance_mask(gt_path)
            pred = read_instance_mask(pred_path)
            m = compute_instance_metrics(pred, gt)
            row = {"model": model_name, "image_name": gt_path.name, **m}
            per_image_rows.append(row)
            model_rows.append(m)

        if model_rows:
            agg = aggregate_semantic_metrics(model_rows)
            summary_rows.append({"model": model_name, "n_images": len(model_rows), **agg})

    df_per_img = pd.DataFrame(per_image_rows)
    df_summary = pd.DataFrame(summary_rows)
    p_per = atomic_write_csv(df_per_img, Path(out_dir) / f"metrics_{prefix}_test_per_image.csv")
    p_sum = atomic_write_csv(df_summary, Path(out_dir) / f"metrics_{prefix}_test.csv")
    return p_sum, p_per
