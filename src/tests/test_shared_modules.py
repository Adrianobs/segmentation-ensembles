"""Tests for shared modules: 2/3/5 channels, native instance targets, semantic & instance metrics."""

import numpy as np
import torch

from pipelines_segmentacao.src.shared.datasets import build_multichannel_input, extract_instance_targets
from pipelines_segmentacao.src.shared.metrics_instance import compute_instance_metrics
from pipelines_segmentacao.src.shared.metrics_semantic import compute_semantic_metrics

def test_multichannel_inputs():
    rgb = np.random.randint(0, 255, (64, 64, 3), dtype=np.uint8)
    for ch in (2, 3, 5):
        out = build_multichannel_input(rgb, in_channels=ch)
        assert out.shape == (ch, 64, 64)
        assert out.dtype == np.float32

def test_extract_instance_targets():
    inst = np.zeros((64, 64), dtype=np.int32)
    inst[5:15, 5:15] = 1
    inst[30:45, 30:45] = 2
    t = extract_instance_targets(inst)
    assert t["boxes"].shape == (2, 4)
    assert t["masks"].shape == (2, 64, 64)
    assert torch.all(t["labels"] == 1)

def test_semantic_metrics_perfect():
    gt = np.zeros((32, 32), dtype=np.uint8)
    gt[8:24, 8:24] = 1
    m = compute_semantic_metrics(gt, gt)
    assert len(m) == 39
    assert m["dice"] == 1.0
    assert m["iou"] == 1.0
    assert m["hd95"] == 0.0

def test_instance_metrics_perfect():
    gt = np.zeros((32, 32), dtype=np.int32)
    gt[4:12, 4:12] = 1
    gt[18:28, 18:28] = 2
    m = compute_instance_metrics(gt, gt)
    assert m["PQ"] == 1.0
    assert m["AJI"] == 1.0
    assert m["AP50"] == 1.0
