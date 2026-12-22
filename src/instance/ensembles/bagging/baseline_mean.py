"""Baseline mean bagging strategy for instance ensembles."""

from __future__ import annotations

from typing import Any

import numpy as np

from ..base import InstanceEnsembleStrategy, InstancePrediction
from ..matching import cluster_predictions, normalize_model_preds
from ..registry import register_instance_ensemble


@register_instance_ensemble("instance_baseline_mean")
class InstanceBaselineMeanEnsemble(InstanceEnsembleStrategy):
    """Averages soft masks and boxes per cluster weighted by agreeing expert fraction."""

    def __init__(
        self,
        iou_threshold: float = 0.5,
        matching_algorithm: str = "hungarian",
        min_votes: int = 1,
        use_mask_iou: bool = True,
    ) -> None:
        self.iou_threshold = float(iou_threshold)
        self.matching_algorithm = str(matching_algorithm)
        self.min_votes = int(min_votes)
        self.use_mask_iou = bool(use_mask_iou)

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
            mean_box = np.mean(np.stack([i.box for i in cl.instances], axis=0), axis=0)
            mean_mask = np.clip(
                np.mean(np.stack([i.mask for i in cl.instances], axis=0), axis=0),
                0.0,
                1.0,
            ).astype(np.float32)
            mean_score = float(np.mean([i.score for i in cl.instances]))
            vote_frac = float(n_votes / n_experts)
            final_score = float(np.clip(mean_score * vote_frac, 0.0, 1.0))

            out_boxes.append([float(v) for v in mean_box])
            out_labels.append(int(cl.instances[0].label))
            out_scores.append(final_score)
            out_masks.append(mean_mask)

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
