"""39 semantic segmentation metrics per image and aggregated."""

from __future__ import annotations

import math

import cv2
import numpy as np
from scipy.ndimage import distance_transform_edt

def _safe_div(num: float, den: float, default: float = 0.0) -> float:
    return float(num / den) if den > 0 else float(default)

def confusion_counts(pred: np.ndarray, gt: np.ndarray) -> dict[str, int]:
    """Compute TP, FP, FN, TN for binary {0, 1} masks."""
    p = pred.astype(bool)
    g = gt.astype(bool)
    tp = int(np.logical_and(p, g).sum())
    fp = int(np.logical_and(p, ~g).sum())
    fn = int(np.logical_and(~p, g).sum())
    tn = int(np.logical_and(~p, ~g).sum())
    return {"tp": tp, "fp": fp, "fn": fn, "tn": tn}

def _surface_distances(pred: np.ndarray, gt: np.ndarray) -> np.ndarray:
    """Compute bidirectional surface distances between binary masks."""
    p = pred.astype(bool)
    g = gt.astype(bool)
    if not p.any() and not g.any():
        return np.array([0.0], dtype=np.float64)
    if not p.any() or not g.any():
        h, w = p.shape
        return np.array([math.hypot(h, w)], dtype=np.float64)

    p_border = p ^ cv2.erode(p.astype(np.uint8), np.ones((3, 3), np.uint8)).astype(bool)
    g_border = g ^ cv2.erode(g.astype(np.uint8), np.ones((3, 3), np.uint8)).astype(bool)

    dt_g = distance_transform_edt(~g_border)
    dt_p = distance_transform_edt(~p_border)

    d_pg = dt_g[p_border] if p_border.any() else np.array([0.0])
    d_gp = dt_p[g_border] if g_border.any() else np.array([0.0])
    return np.concatenate([d_pg, d_gp]).astype(np.float64)

def compute_semantic_metrics(pred: np.ndarray, gt: np.ndarray) -> dict[str, float]:
    """Compute 39 semantic segmentation metrics for a single binary mask pair."""
    c = confusion_counts(pred, gt)
    tp, fp, fn, tn = c["tp"], c["fp"], c["fn"], c["tn"]
    total = tp + fp + fn + tn

    precision = _safe_div(tp, tp + fp)
    recall = _safe_div(tp, tp + fn)
    specificity = _safe_div(tn, tn + fp)
    npv = _safe_div(tn, tn + fn)
    fpr = _safe_div(fp, fp + tn)
    fnr = _safe_div(fn, fn + tp)
    fdr = _safe_div(fp, fp + tp)
    for_rate = _safe_div(fn, fn + tn)

    accuracy = _safe_div(tp + tn, total)
    balanced_accuracy = 0.5 * (recall + specificity)
    dice = _safe_div(2 * tp, 2 * tp + fp + fn)
    iou = _safe_div(tp, tp + fp + fn)
    tn_iou = _safe_div(tn, tn + fp + fn)
    miou = 0.5 * (iou + tn_iou)
    f2 = _safe_div(5 * precision * recall, 4 * precision + recall)
    f0_5 = _safe_div(1.25 * precision * recall, 0.25 * precision + recall)

    mcc_den = math.sqrt(float((tp + fp) * (tp + fn) * (tn + fp) * (tn + fn)))
    mcc = _safe_div(tp * tn - fp * fn, mcc_den)

    pe = _safe_div((tp + fp) * (tp + fn) + (fn + tn) * (fp + tn), total * total)
    kappa = _safe_div(accuracy - pe, 1.0 - pe)
    youden_j = recall + specificity - 1.0
    g_mean = math.sqrt(max(0.0, recall * specificity))

    vol_sim = 1.0 - _safe_div(abs(fn - fp), 2 * tp + fp + fn)
    pred_area = float(tp + fp)
    gt_area = float(tp + fn)
    area_ratio = _safe_div(pred_area, gt_area, default=1.0 if pred_area == 0 else 0.0)
    rel_vol_diff = _safe_div(pred_area - gt_area, gt_area)
    abs_vol_diff = abs(pred_area - gt_area)

    dists = _surface_distances(pred, gt)
    hd = float(np.max(dists))
    hd95 = float(np.percentile(dists, 95))
    asd = float(np.mean(dists))
    assd = float(np.mean(dists))
    msd = float(np.median(dists))
    rms_sd = float(np.sqrt(np.mean(dists ** 2)))

    # Boundary F1 at 2px tolerance
    bf_prec = float(np.mean(dists <= 2.0))
    boundary_f1 = bf_prec

    lr_pos = _safe_div(recall, fpr, default=0.0)
    lr_neg = _safe_div(fnr, specificity, default=0.0)
    dor = _safe_div(tp * tn, fp * fn)

    return {
        "tp": float(tp),
        "fp": float(fp),
        "fn": float(fn),
        "tn": float(tn),
        "dice": dice,
        "iou": iou,
        "miou": miou,
        "precision": precision,
        "recall": recall,
        "specificity": specificity,
        "npv": npv,
        "fpr": fpr,
        "fnr": fnr,
        "fdr": fdr,
        "for": for_rate,
        "accuracy": accuracy,
        "balanced_accuracy": balanced_accuracy,
        "f2_score": f2,
        "f0_5_score": f0_5,
        "mcc": mcc,
        "kappa": kappa,
        "youden_j": youden_j,
        "g_mean": g_mean,
        "volumetric_similarity": vol_sim,
        "pred_area": pred_area,
        "gt_area": gt_area,
        "area_ratio": area_ratio,
        "rel_vol_diff": rel_vol_diff,
        "abs_vol_diff": abs_vol_diff,
        "hd": hd,
        "hd95": hd95,
        "asd": asd,
        "assd": assd,
        "msd": msd,
        "rms_sd": rms_sd,
        "boundary_f1": boundary_f1,
        "lr_pos": lr_pos,
        "lr_neg": lr_neg,
        "dor": dor,
    }

def aggregate_semantic_metrics(per_image: list[dict[str, float]]) -> dict[str, float]:
    """Aggregate per-image semantic metrics into mean and std."""
    if not per_image:
        return {}
    keys = [k for k in per_image[0].keys() if k not in ("image_name", "model", "ensemble")]
    agg: dict[str, float] = {}
    for k in keys:
        vals = [float(row[k]) for row in per_image if k in row and not math.isnan(float(row[k]))]
        agg[f"{k}_mean"] = float(np.mean(vals)) if vals else 0.0
        agg[f"{k}_std"] = float(np.std(vals)) if vals else 0.0
    return agg
