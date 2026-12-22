"""Boundary-aware fusion bagging strategy for instance ensembles."""

from __future__ import annotations

from typing import Any

import numpy as np

from ..base import InstanceEnsembleStrategy, InstancePrediction
from ..features import compute_boundary_band
from ..matching import cluster_predictions, mask_iou, normalize_model_preds
from ..registry import register_instance_ensemble


@register_instance_ensemble("instance_boundary_aware_fusion")
class InstanceBoundaryAwareFusionEnsemble(InstanceEnsembleStrategy):
    """Separates interior and boundary band to weight boundary pixels by expert confidence."""

    def __init__(
        self,
        iou_threshold: float = 0.5,
        matching_algorithm: str = "hungarian",
        min_votes: int = 1,
        boundary_width: int = 3,
        use_mask_iou: bool = True,
    ) -> None:
        self.iou_threshold = float(iou_threshold)
        self.matching_algorithm = str(matching_algorithm)
        self.min_votes = int(min_votes)
        self.boundary_width = int(boundary_width)
        self.use_mask_iou = bool(use_mask_iou)
        self.boundary_scores_: dict[str, float] = {}
        self.is_fitted_: bool = False

    def fit(
        self,
        val_preds: list[dict[str, dict[str, Any]]],
        val_gts: list[dict[str, Any]],
    ) -> InstanceBoundaryAwareFusionEnsemble:
        """Estimate per-expert boundary performance strictly on validation split."""
        if not val_preds or not val_gts or len(val_preds) != len(val_gts):
            return self
        scores_by_expert: dict[str, list[float]] = {}
        for img_preds, gt in zip(val_preds, val_gts):
            _, by_model = normalize_model_preds(img_preds)
            gt_masks = [np.asarray(m, dtype=np.float32) for m in gt.get("masks", [])]
            for model_id, items in by_model.items():
                if not gt_masks or not items:
                    scores_by_expert.setdefault(model_id, []).append(0.0)
                    continue
                for inst in items:
                    best_gt = max(gt_masks, key=lambda gm: mask_iou(inst.mask, gm))
                    band = compute_boundary_band(best_gt, width=self.boundary_width)
                    if np.any(band):
                        gt_b = (best_gt[band] >= 0.5).astype(np.float32)
                        pr_b = np.clip(inst.mask[band], 0.0, 1.0)
                        acc = float(1.0 - np.mean(np.abs(pr_b - gt_b)))
                        scores_by_expert.setdefault(model_id, []).append(acc)
        self.boundary_scores_ = {
            m: float(np.clip(np.mean(vals), 1e-3, 1.0)) if vals else 0.5
            for m, vals in scores_by_expert.items()
        }
        self.is_fitted_ = True
        return self

    def predict(
        self,
        model_preds: dict[str, dict[str, Any]] | list[InstancePrediction],
    ) -> dict[str, Any]:
        if isinstance(model_preds, list):
            preds_dict = {p.model_id: p.to_dict() for p in model_preds}
        else:
            preds_dict = model_preds
        if not preds_dict:
            raise ValueError("model_preds must be non-empty.")

        image_id, by_model = normalize_model_preds(preds_dict)
        n_experts = max(len(by_model), 1)
        clusters = cluster_predictions(
            by_model,
            iou_threshold=self.iou_threshold,
            algorithm=self.matching_algorithm,
            use_mask=self.use_mask_iou,
        )

        out_boxes: list[list[float]] = []
        out_labels: list[int] = []
        out_scores: list[float] = []
        out_masks: list[np.ndarray] = []

        for cl in clusters:
            n_votes = len(cl.instances)
            if n_votes < self.min_votes:
                continue
            masks = np.stack([i.mask for i in cl.instances], axis=0)
            boxes = np.stack([i.box for i in cl.instances], axis=0)
            consensus = np.mean(masks, axis=0)
            band = compute_boundary_band(consensus, width=self.boundary_width)

            # Weight experts on boundary by fitted score or local confidence
            b_weights = np.array(
                [
                    self.boundary_scores_.get(
                        inst.model_id,
                        float(np.mean(np.maximum(inst.mask[band], 1.0 - inst.mask[band])))
                        if np.any(band)
                        else float(inst.score),
                    )
                    for inst in cl.instances
                ],
                dtype=np.float32,
            )
            w_sum = float(np.sum(b_weights))
            b_weights = b_weights / w_sum if w_sum > 0.0 else np.full_like(b_weights, 1.0 / n_votes)

            boundary_mask = np.sum(masks * b_weights[:, None, None], axis=0)
            fused_mask = consensus.copy()
            if np.any(band):
                fused_mask[band] = boundary_mask[band]
            fused_mask = np.clip(fused_mask, 0.0, 1.0).astype(np.float32)

            mean_box = np.mean(boxes, axis=0)
            mean_score = float(np.mean([i.score for i in cl.instances]))
            final_score = float(np.clip(mean_score * (n_votes / n_experts), 0.0, 1.0))

            out_boxes.append([float(v) for v in mean_box])
            out_labels.append(int(cl.instances[0].label))
            out_scores.append(final_score)
            out_masks.append(fused_mask)

        return {
            "image_id": image_id,
            "model_id": f"ensemble:{self.name}",
            "boxes": out_boxes,
            "labels": out_labels,
            "scores": out_scores,
            "masks": out_masks,
            "metadata": {
                "method": self.name,
                "source_models": sorted(by_model.keys()),
                "boundary_width": self.boundary_width,
                "is_fitted": self.is_fitted_,
                "n_clusters": len(out_boxes),
            },
        }

    def fuse(
        self,
        predictions: list[InstancePrediction],
        **kwargs: Any,
    ) -> InstancePrediction:
        res = self.predict(predictions)
        return InstancePrediction(
            image_id=res["image_id"],
            model_id=res["model_id"],
            boxes=res["boxes"],
            labels=res["labels"],
            scores=res["scores"],
            masks=res["masks"],
            metadata=res["metadata"],
        )
