"""Instance segmentation metrics: PQ, DQ, SQ, AJI, AJI+, AP50, AP75, mAP (vectorized)."""

from __future__ import annotations

from typing import Optional

import numpy as np

from .metrics_semantic import compute_semantic_metrics

def _pairwise_iou(pred_mask: np.ndarray, gt_mask: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Compute pairwise IoU matrix in a single vectorized pass using np.bincount."""
    pred_ids = np.unique(pred_mask)
    pred_ids = pred_ids[pred_ids > 0]
    gt_ids = np.unique(gt_mask)
    gt_ids = gt_ids[gt_ids > 0]

    if len(pred_ids) == 0 or len(gt_ids) == 0:
        return (
            np.zeros((len(pred_ids), len(gt_ids)), dtype=np.float64),
            pred_ids,
            gt_ids,
            np.zeros(len(pred_ids), dtype=np.int64),
            np.zeros(len(gt_ids), dtype=np.int64),
        )

    # Remap IDs to contiguous 1..P and 1..G for compact bincount
    p_remap = np.zeros(int(pred_ids.max()) + 1, dtype=np.int64)
    p_remap[pred_ids] = np.arange(1, len(pred_ids) + 1, dtype=np.int64)
    g_remap = np.zeros(int(gt_ids.max()) + 1, dtype=np.int64)
    g_remap[gt_ids] = np.arange(1, len(gt_ids) + 1, dtype=np.int64)

    p_idx = p_remap[pred_mask]
    g_idx = g_remap[gt_mask]

    p_areas = np.bincount(p_idx.ravel(), minlength=len(pred_ids) + 1)[1:]
    g_areas = np.bincount(g_idx.ravel(), minlength=len(gt_ids) + 1)[1:]

    stride = len(gt_ids) + 1
    joint = p_idx.ravel() * stride + g_idx.ravel()
    counts = np.bincount(joint, minlength=(len(pred_ids) + 1) * stride)
    inter_mat = counts.reshape(len(pred_ids) + 1, stride)[1:, 1:].astype(np.float64)

    union_mat = p_areas[:, None] + g_areas[None, :] - inter_mat
    iou_mat = np.where(union_mat > 0, inter_mat / np.maximum(union_mat, 1e-12), 0.0)
    return iou_mat, pred_ids, gt_ids, p_areas, g_areas

def _pq_dq_sq_from_iou(iou_mat: np.ndarray, n_pred: int, n_gt: int, iou_thresh: float = 0.5) -> dict[str, float]:
    if n_pred == 0 and n_gt == 0:
        return {"PQ": 1.0, "DQ": 1.0, "SQ": 1.0}
    if n_pred == 0 or n_gt == 0:
        return {"PQ": 0.0, "DQ": 0.0, "SQ": 0.0}

    rows, cols = np.where(iou_mat >= iou_thresh)
    if len(rows) == 0:
        return {"PQ": 0.0, "DQ": 0.0, "SQ": 0.0}

    order = np.argsort(-iou_mat[rows, cols])
    matched_p = set()
    matched_g = set()
    tp = 0
    iou_sum = 0.0
    for idx in order:
        i, j = int(rows[idx]), int(cols[idx])
        if i not in matched_p and j not in matched_g:
            matched_p.add(i)
            matched_g.add(j)
            tp += 1
            iou_sum += float(iou_mat[i, j])

    fp = n_pred - tp
    fn = n_gt - tp
    dq = tp / (tp + 0.5 * fp + 0.5 * fn) if (tp + fp + fn) > 0 else 0.0
    sq = iou_sum / tp if tp > 0 else 0.0
    return {"PQ": float(dq * sq), "DQ": float(dq), "SQ": float(sq)}

def _aji_from_iou(
    iou_mat: np.ndarray,
    p_areas: np.ndarray,
    g_areas: np.ndarray,
    plus: bool = False,
) -> float:
    n_pred, n_gt = iou_mat.shape
    if n_pred == 0 and n_gt == 0:
        return 1.0
    if n_pred == 0 or n_gt == 0:
        return 0.0

    # Recover intersection from iou = inter / (pa + ga - inter) -> inter = iou * (pa + ga) / (1 + iou)
    inter_mat = (iou_mat * (p_areas[:, None] + g_areas[None, :])) / (1.0 + iou_mat)

    overall_inter = 0.0
    overall_union = 0.0
    used_preds = set()

    for j in range(n_gt):
        best_i = int(np.argmax(iou_mat[:, j]))
        if iou_mat[best_i, j] > 0 and (not plus or best_i not in used_preds):
            inter = float(inter_mat[best_i, j])
            overall_inter += inter
            overall_union += float(p_areas[best_i] + g_areas[j] - inter)
            used_preds.add(best_i)
        else:
            overall_union += float(g_areas[j])

    for i in range(n_pred):
        if i not in used_preds:
            overall_union += float(p_areas[i])

    return float(overall_inter / overall_union) if overall_union > 0 else 0.0

def _ap_from_iou(
    iou_mat: np.ndarray,
    iou_thresh: float = 0.5,
    scores: Optional[np.ndarray] = None,
) -> float:
    n_pred, n_gt = iou_mat.shape
    if n_gt == 0 and n_pred == 0:
        return 1.0
    if n_gt == 0 or n_pred == 0:
        return 0.0

    order = np.argsort(-scores) if scores is not None and len(scores) == n_pred else np.arange(n_pred)
    matched_g = set()
    tps = np.zeros(len(order), dtype=np.float64)
    fps = np.zeros(len(order), dtype=np.float64)

    for idx, i in enumerate(order):
        best_j = int(np.argmax(iou_mat[i]))
        if iou_mat[i, best_j] >= iou_thresh and best_j not in matched_g:
            tps[idx] = 1.0
            matched_g.add(best_j)
        else:
            fps[idx] = 1.0

    tp_cum = np.cumsum(tps)
    fp_cum = np.cumsum(fps)
    recalls = tp_cum / n_gt
    precisions = tp_cum / np.maximum(tp_cum + fp_cum, 1e-8)

    mrec = np.concatenate(([0.0], recalls, [1.0]))
    mpre = np.concatenate(([0.0], precisions, [0.0]))
    for i in range(len(mpre) - 2, -1, -1):
        mpre[i] = max(mpre[i], mpre[i + 1])
    idx_chg = np.where(mrec[1:] != mrec[:-1])[0]
    return float(np.sum((mrec[idx_chg + 1] - mrec[idx_chg]) * mpre[idx_chg + 1]))

def compute_instance_metrics(
    pred_mask: np.ndarray,
    gt_mask: np.ndarray,
    scores: Optional[np.ndarray] = None,
) -> dict[str, float]:
    """Compute all instance metrics (PQ, DQ, SQ, AJI, AJI+, AP50, AP75, mAP) + binarized semantic metrics."""
    iou_mat, pred_ids, gt_ids, p_areas, g_areas = _pairwise_iou(pred_mask, gt_mask)
    n_pred, n_gt = len(pred_ids), len(gt_ids)

    pq_dict = _pq_dq_sq_from_iou(iou_mat, n_pred, n_gt, iou_thresh=0.5)
    aji = _aji_from_iou(iou_mat, p_areas, g_areas, plus=False)
    aji_plus = _aji_from_iou(iou_mat, p_areas, g_areas, plus=True)
    ap50 = _ap_from_iou(iou_mat, iou_thresh=0.50, scores=scores)
    ap75 = _ap_from_iou(iou_mat, iou_thresh=0.75, scores=scores)
    aps = [_ap_from_iou(iou_mat, iou_thresh=t, scores=scores) for t in np.arange(0.50, 1.00, 0.05)]
    map_val = float(np.mean(aps))

    sem_metrics = compute_semantic_metrics((pred_mask > 0).astype(np.uint8), (gt_mask > 0).astype(np.uint8))
    return {
        **pq_dict,
        "AJI": aji,
        "AJI_plus": aji_plus,
        "AP50": ap50,
        "AP75": ap75,
        "mAP": map_val,
        **sem_metrics,
    }
