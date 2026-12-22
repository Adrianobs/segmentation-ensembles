"""Hard example reweighting component for sequential boosting rounds."""

from __future__ import annotations

from typing import Any

import numpy as np

from ..base import InstanceEnsembleStrategy, InstancePrediction
from ..matching import mask_iou
from ..registry import register_instance_ensemble


@register_instance_ensemble("instance_hard_example_reweight")
class InstanceHardExampleReweight(InstanceEnsembleStrategy):
    """Generates per-image sample weights focused on FN, FP, and low-IoU boundaries."""

    def __init__(
        self,
        iou_threshold: float = 0.5,
        reweight_alpha: float = 2.0,
        base_weight: float = 1.0,
    ) -> None:
        self.iou_threshold = float(iou_threshold)
        self.reweight_alpha = max(float(reweight_alpha), 0.0)
        self.base_weight = max(float(base_weight), 1e-6)
        self.sample_weights_: dict[str, float] = {}
        self.is_fitted_: bool = False

    def compute_weights(
        self,
        stage_preds: list[dict[str, Any]],
        stage_gts: list[dict[str, Any]],
    ) -> dict[str, float]:
        """Compute normalized sample weights emphasizing FN, FP, and low-IoU instances."""
        if len(stage_preds) != len(stage_gts):
            raise ValueError("stage_preds and stage_gts must have the same length.")
        if not stage_preds:
            return {}

        raw_weights: dict[str, float] = {}
        for pred, gt in zip(stage_preds, stage_gts):
            image_id = str(gt.get("image_id", pred.get("image_id", "unknown")))
            pred_masks = [np.asarray(m, dtype=np.float32) for m in pred.get("masks", [])]
            gt_masks = [np.asarray(m, dtype=np.float32) for m in gt.get("masks", [])]

            fn_count = 0
            low_iou_penalty = 0.0
            matched_preds: set[int] = set()

            for gm in gt_masks:
                if not pred_masks:
                    fn_count += 1
                    continue
                ious = [mask_iou(pm, gm) for pm in pred_masks]
                best_idx = int(np.argmax(ious))
                best_iou = float(ious[best_idx])
                if best_iou < self.iou_threshold:
                    fn_count += 1
                    low_iou_penalty += 1.0 - best_iou
                else:
                    matched_preds.add(best_idx)
                    low_iou_penalty += max(0.0, 1.0 - best_iou)

            fp_count = max(0, len(pred_masks) - len(matched_preds))
            difficulty = float(fn_count + fp_count) + low_iou_penalty
            raw_weights[image_id] = self.base_weight + self.reweight_alpha * difficulty

        mean_w = float(np.mean(list(raw_weights.values())))
        if mean_w > 0.0:
            normalized = {k: float(v / mean_w) for k, v in raw_weights.items()}
        else:
            normalized = {k: 1.0 for k in raw_weights}

        self.sample_weights_ = normalized
        self.is_fitted_ = True
        return normalized

    def fit(
        self,
        val_preds: list[dict[str, dict[str, Any]]] | list[dict[str, Any]],
        val_gts: list[dict[str, Any]],
    ) -> InstanceHardExampleReweight:
        """Fit sample weights from previous-stage predictions and ground truths."""
        if not val_preds or not val_gts:
            return self
        flat_preds: list[dict[str, Any]] = []
        for entry in val_preds:
            if "masks" in entry or "boxes" in entry:
                flat_preds.append(entry)
            else:
                # Take the first expert entry if dict[model_id, pred] is supplied
                first_pred = next(iter(entry.values())) if entry else {}
                flat_preds.append(first_pred)
        self.compute_weights(flat_preds, val_gts)
        return self

    def predict(
        self,
        model_preds: dict[str, dict[str, Any]] | list[InstancePrediction],
    ) -> dict[str, Any]:
        """Pass through first prediction while attaching computed sample weights in metadata."""
        if isinstance(model_preds, list):
            if not model_preds:
                raise ValueError("model_preds must be non-empty.")
            base_pred = model_preds[0].to_dict()
        else:
            if not model_preds:
                raise ValueError("model_preds must be non-empty.")
            first_key = sorted(model_preds.keys())[0]
            base_pred = dict(model_preds[first_key])

        image_id = str(base_pred.get("image_id", "unknown"))
        return {
            "image_id": image_id,
            "model_id": f"ensemble:{self.name}",
            "boxes": list(base_pred.get("boxes", [])),
            "labels": list(base_pred.get("labels", [])),
            "scores": list(base_pred.get("scores", [])),
            "masks": list(base_pred.get("masks", [])),
            "metadata": {
                "method": self.name,
                "is_fitted": self.is_fitted_,
                "sample_weight": float(self.sample_weights_.get(image_id, 1.0)),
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
