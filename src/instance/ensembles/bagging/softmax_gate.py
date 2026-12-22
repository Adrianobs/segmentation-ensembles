"""Softmax gate bagging strategy for instance ensembles."""

from __future__ import annotations

from typing import Any

import numpy as np

from ..base import InstanceEnsembleStrategy, InstancePrediction
from ..features import mask_entropy
from ..matching import cluster_predictions, mask_iou, normalize_model_preds
from ..registry import register_instance_ensemble


def _softmax(logits: np.ndarray) -> np.ndarray:
    shifted = logits - np.max(logits)
    exps = np.exp(shifted)
    denom = np.sum(exps)
    if denom <= 0.0:
        return np.full_like(logits, 1.0 / max(len(logits), 1), dtype=np.float32)
    return (exps / denom).astype(np.float32)


@register_instance_ensemble("instance_softmax_gate")
class InstanceSoftmaxGateEnsemble(InstanceEnsembleStrategy):
    """Weights per-expert soft masks and boxes using a validation-fitted softmax gate."""

    def __init__(
        self,
        iou_threshold: float = 0.5,
        matching_algorithm: str = "hungarian",
        min_votes: int = 1,
        use_mask_iou: bool = True,
        temperature: float = 1.0,
    ) -> None:
        self.iou_threshold = float(iou_threshold)
        self.matching_algorithm = str(matching_algorithm)
        self.min_votes = int(min_votes)
        self.use_mask_iou = bool(use_mask_iou)
        self.temperature = max(float(temperature), 1e-3)
        # Learnable gate parameters for [score, -entropy, expert_prior]
        self.weights_ = np.array([1.0, 0.5, 1.0], dtype=np.float32)
        self.expert_priors_: dict[str, float] = {}
        self.is_fitted_: bool = False

    def fit(
        self,
        val_preds: list[dict[str, dict[str, Any]]],
        val_gts: list[dict[str, Any]],
    ) -> InstanceSoftmaxGateEnsemble:
        """Fit expert priors exclusively on validation predictions and ground truths."""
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
                best_ious = [
                    max(mask_iou(inst.mask, gm) for gm in gt_masks)
                    for inst in items
                ]
                scores_by_expert.setdefault(model_id, []).append(float(np.mean(best_ious)))

        self.expert_priors_ = {
            m: float(np.mean(vals)) if vals else 0.0
            for m, vals in scores_by_expert.items()
        }
        self.is_fitted_ = True
        return self

    def _compute_weights(self, instances: list[Any]) -> np.ndarray:
        logits = []
        for inst in instances:
            ent = mask_entropy(inst.mask)
            prior = self.expert_priors_.get(inst.model_id, 0.5)
            feat = np.array([float(inst.score), -ent, prior], dtype=np.float32)
            logits.append(float(np.dot(self.weights_, feat)) / self.temperature)
        return _softmax(np.array(logits, dtype=np.float32))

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
            w = self._compute_weights(cl.instances)
            boxes = np.stack([i.box for i in cl.instances], axis=0)
            masks = np.stack([i.mask for i in cl.instances], axis=0)
            scores = np.array([i.score for i in cl.instances], dtype=np.float32)

            fused_box = np.sum(boxes * w[:, None], axis=0)
            fused_mask = np.clip(
                np.sum(masks * w[:, None, None], axis=0),
                0.0,
                1.0,
            ).astype(np.float32)
            fused_score = float(np.clip(np.sum(scores * w) * (n_votes / n_experts), 0.0, 1.0))

            out_boxes.append([float(v) for v in fused_box])
            out_labels.append(int(cl.instances[0].label))
            out_scores.append(fused_score)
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
