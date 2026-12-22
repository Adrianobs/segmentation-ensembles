"""Unit tests for instance pipeline ensemble, contribution, and uncertainty integration."""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
import pandas as pd

from src.config import PipelineConfig
from src.instance.pipeline import (
    run_instance_contribution,
    run_instance_ensembles,
    run_instance_uncertainty,
)


def _setup_synthetic_instance_outputs(tmp_path: Path) -> tuple[PipelineConfig, list[str]]:
    cfg = PipelineConfig(
        base_dir=tmp_path,
        dataset="synth",
        resolution="32x32",
        instance={
            "score_threshold": 0.5,
            "ensembles": {
                "score_threshold": 0.5,
                "methods": {
                    "instance_baseline_mean": {"enabled": True},
                    "instance_hard_example_reweight": {"enabled": False},
                },
            },
        },
    )
    run_names = ["maskrcnn__m1", "maskrcnn__m2"]
    for idx, rname in enumerate(run_names):
        mdir = cfg.instance_outputs_dir / cfg.dataset / cfg.resolution / rname / "test" / "instance_masks"
        mdir.mkdir(parents=True, exist_ok=True)
        mask = np.zeros((32, 32), dtype=np.int32)
        cv2.circle(mask, (10, 10), 4, 1, -1)
        if idx == 1:
            cv2.circle(mask, (22, 22), 4, 2, -1)
        np.save(mdir / "img_0.npy", mask)
        cv2.imwrite(str(mdir / "img_0.png"), mask.astype(np.uint16))
    return cfg, run_names


def test_run_instance_ensembles_creates_enabled_only(tmp_path: Path) -> None:
    cfg, run_names = _setup_synthetic_instance_outputs(tmp_path)
    out = run_instance_ensembles(cfg, run_names)
    assert "instance_baseline_mean" in out
    assert "instance_hard_example_reweight" not in out
    npy_path = out["instance_baseline_mean"]["test"] / "img_0.npy"
    assert npy_path.exists()
    arr = np.load(npy_path)
    assert arr.shape == (32, 32)
    assert arr.dtype == np.int32


def test_run_instance_contribution_writes_csv(tmp_path: Path) -> None:
    cfg, run_names = _setup_synthetic_instance_outputs(tmp_path)
    out_csv = run_instance_contribution(cfg, run_names)
    assert out_csv is not None and out_csv.exists()
    df = pd.read_csv(out_csv)
    assert list(df.columns) == ["model", "mean_instances", "agreement_with_union"]
    assert len(df) == 2


def test_run_instance_uncertainty_writes_csv(tmp_path: Path) -> None:
    cfg, run_names = _setup_synthetic_instance_outputs(tmp_path)
    out_csv = run_instance_uncertainty(cfg, run_names)
    assert out_csv is not None and out_csv.exists()
    df = pd.read_csv(out_csv)
    assert list(df.columns) == ["image", "mean_iou_disagreement", "instance_count_std"]
    assert len(df) == 1
    assert float(df.loc[0, "instance_count_std"]) > 0.0
