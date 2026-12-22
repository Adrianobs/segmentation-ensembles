"""Unit tests for configurable inference_splits and test-only reporting."""

from __future__ import annotations

import json
from pathlib import Path
from unittest.mock import MagicMock, patch

import cv2
import jsonschema
import numpy as np
import pandas as pd
import pytest

from src.config import PipelineConfig, load_config
from src.instance.pipeline import run_instance_contribution, run_instance_ensembles, run_instance_uncertainty
from src.reporting.html_report import generate_html_reports
from src.semantic.pipeline import run_contribution, run_ensembles


def test_config_schema_validates_inference_splits_and_report_split() -> None:
    schema_path = Path("schemas/config.schema.json")
    schema = json.loads(schema_path.read_text(encoding="utf-8"))

    cfg = load_config("config.yaml")
    assert cfg.inference_splits == ["train", "val", "test"]
    assert cfg.report_split == "test"
    assert cfg.get_inference_splits("semantic") == ["train", "val", "test"]
    assert cfg.get_inference_splits("instance") == ["train", "val", "test"]
    assert cfg.get_inference_splits("panoptic") == ["train", "val", "test"]

    import yaml

    raw = yaml.safe_load(Path("config.yaml").read_text(encoding="utf-8"))
    jsonschema.validate(instance=raw, schema=schema)

    # report_split != "test" must be rejected
    bad_raw = dict(raw)
    bad_raw["report_split"] = "val"
    with pytest.raises(jsonschema.ValidationError):
        jsonschema.validate(instance=bad_raw, schema=schema)


def test_config_load_rejects_invalid_report_split(tmp_path: Path) -> None:
    bad_cfg = tmp_path / "bad.yaml"
    bad_cfg.write_text("seed: 1\nreport_split: val\n", encoding="utf-8")
    with pytest.raises(ValueError, match="report_split"):
        load_config(bad_cfg)


def test_config_defaults_and_overrides() -> None:
    cfg = PipelineConfig(
        inference_splits=["val", "test"],
        semantic={"inference_splits": ["train", "test"]},
        ensembles={"inference_splits": ["test"]},
        instance={"inference_splits": ["train", "val"], "ensembles": {"inference_splits": ["val", "test"]}},
        panoptic={"enabled": False, "inference_splits": ["test"]},
    )
    assert cfg.get_inference_splits("global") == ["val", "test"]
    assert cfg.get_inference_splits("semantic") == ["train", "test"]
    assert cfg.get_inference_splits("semantic_ensembles") == ["test"]
    assert cfg.get_inference_splits("instance") == ["train", "val"]
    assert cfg.get_inference_splits("instance_ensembles") == ["val", "test"]
    assert cfg.get_inference_splits("panoptic") == ["test"]


def test_semantic_ensembles_isolated_per_split(tmp_path: Path) -> None:
    cfg = PipelineConfig(
        dataset="ds",
        resolution="64x64",
        inference_splits=["train", "val", "test"],
        paths={
            "semantic_outputs_root": str(tmp_path / "semantic_outputs"),
            "ensembles_root": str(tmp_path / "ensembles"),
            "analysis_root": str(tmp_path / "analysis"),
        },
        ensembles={"methods": ["uniform"]},
        base_dir=tmp_path,
    )
    runs = ["m1", "m2"]
    for split, val in [("train", 0.2), ("val", 0.5), ("test", 0.9)]:
        for r in runs:
            pdir = cfg.semantic_outputs_dir / "ds" / "64x64" / r / split / "probs"
            pdir.mkdir(parents=True, exist_ok=True)
            np.save(pdir / "img0.npy", np.full((8, 8), val, dtype=np.float32))

    out = run_ensembles(cfg, runs)
    assert set(out.keys()) == {"train", "val", "test"}
    for split, expected in [("train", 0.2), ("val", 0.5), ("test", 0.9)]:
        fused = np.load(cfg.ensembles_dir / "ds" / "64x64" / "uniform" / split / "probs" / "img0.npy")
        assert np.allclose(fused, expected, atol=1e-5)

    with pytest.raises(ValueError, match="test"):
        run_contribution(cfg, runs, split="val")


def test_instance_ensembles_fit_uses_only_val(tmp_path: Path) -> None:
    cfg = PipelineConfig(
        dataset="ds",
        resolution="64x64",
        inference_splits=["train", "val", "test"],
        paths={
            "datasets_root": str(tmp_path / "datasets"),
            "instance_outputs_root": str(tmp_path / "instance_outputs"),
            "analysis_root": str(tmp_path / "analysis"),
        },
        instance={
            "score_threshold": 0.5,
            "ensembles": {"score_threshold": 0.5, "methods": {"dummy_fit": {"enabled": True}}},
        },
        base_dir=tmp_path,
    )
    runs = ["maskrcnn__a", "maskrcnn__b"]
    for split in ("train", "val", "test"):
        gt_dir = cfg.dataset_dir / split / "masks"
        gt_dir.mkdir(parents=True, exist_ok=True)
        mask = np.zeros((16, 16), dtype=np.uint8)
        mask[2:6, 2:6] = 1
        cv2.imwrite(str(gt_dir / f"{split}_0.png"), mask)
        for r in runs:
            mdir = cfg.instance_outputs_dir / "ds" / "64x64" / r / split / "instance_masks"
            mdir.mkdir(parents=True, exist_ok=True)
            np.save(mdir / f"{split}_0.npy", mask.astype(np.int32))

    mock_strategy = MagicMock()
    mock_strategy.predict.return_value = {"boxes": [], "labels": [], "scores": [], "masks": []}

    with patch("src.instance.pipeline.build_instance_ensemble", return_value=mock_strategy):
        out = run_instance_ensembles(cfg, runs)

    assert "dummy_fit" in out
    assert set(out["dummy_fit"].keys()) == {"train", "val", "test"}
    mock_strategy.fit.assert_called_once()
    fit_preds, fit_targets = mock_strategy.fit.call_args.args
    assert [t.image_id for t in fit_targets] == ["val_0"]
    assert all(p.image_id == "val_0" for batch in fit_preds for p in batch)

    with pytest.raises(ValueError, match="test"):
        run_instance_contribution(cfg, runs, split="train")
    with pytest.raises(ValueError, match="test"):
        run_instance_uncertainty(cfg, runs, split="val")


def test_html_report_uses_only_test_split(tmp_path: Path) -> None:
    adir = tmp_path / "analysis"
    adir.mkdir(parents=True, exist_ok=True)

    # Non-test CSVs should be ignored completely
    pd.DataFrame([{"model": "leak_train", "dice": 0.99}]).to_csv(adir / "metrics_models_train.csv", index=False)
    pd.DataFrame([{"model": "leak_val", "dice": 0.95}]).to_csv(adir / "metrics_models_val.csv", index=False)

    # Test CSV with mixed split column should be filtered strictly to "test"
    pd.DataFrame(
        [
            {"model": "real_test_model", "dice": 0.80, "split": "test"},
            {"model": "should_be_filtered", "dice": 0.99, "split": "train"},
        ]
    ).to_csv(adir / "metrics_models_test.csv", index=False)
    pd.DataFrame(
        [
            {"model": "real_test_model", "image_name": "a.png", "dice": 0.80, "split": "test"},
            {"model": "should_be_filtered", "image_name": "b.png", "dice": 0.99, "split": "val"},
        ]
    ).to_csv(adir / "metrics_models_test_per_image.csv", index=False)

    reports = generate_html_reports(adir)
    html_text = reports["semantic"].read_text(encoding="utf-8")
    assert "real_test_model" in html_text
    assert "leak_train" not in html_text
    assert "leak_val" not in html_text
    assert "should_be_filtered" not in html_text
