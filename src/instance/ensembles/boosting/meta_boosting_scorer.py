"""Meta-boosting tabular scorer using HistGradientBoostingClassifier."""

from __future__ import annotations

from typing import Any

import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier

from ..base import InstanceEnsembleStrategy, InstancePrediction
from ..features import extract_cluster_features, features_to_vector
from ..matching import cluster_predictions, mask_iou, normalize_model_preds
from ..registry import register_instance_ensemble


@register_instance_ensemble("instance_meta_boosting_scorer")
class InstanceMetaBoostingScorer(InstanceEnsembleStrategy):
    """Recalibrates candidate instance scores using a tabular gradient boosting meta-classifier."""

    def __init__(
        self,
        iou_threshold: float = 0.5,
        matching_algorithm: str = "hungarian",
        min_votes: int = 1,
        boundary_width: int = 3,
        score_threshold: float = 0.5,
        use_mask_iou: bool = True,
        random_state: int = 42,
    ) -> None:
        self.iou_threshold = float(iou_threshold)
        self.matching_algorithm = str(matching_algorithm)
        self.min_votes = int(min_votes)
        self.boundary_width = int(boundary_width)
        self.score_threshold = float(score_threshold)
        self.use_mask_iou = bool(use_mask_iou)
        self.random_state = int(random_state)
        self.classifier_: HistGradientBoostingClassifier | None = None
        self.feature_names_: list[str] | None = None
        self.expert_ids_: list[str] | None = None
        self.is_fitted_: bool = False

    def fit(
        self,
        val_preds: list[dict[str, dict[str, Any]]],
        val_gts: list[dict[str, Any]],
    ) -> InstanceMetaBoostingScorer:
        """Fit HistGradientBoostingClassifier on validation TP/FP candidate clusters."""
        if not val_preds or not val_gts or len(val_preds) != len(val_gts):
            return self

        rows: list[np.ndarray] = []
        targets: list[int] = []
        expert_ids_seen: set[str] = set()

        for img_preds in val_preds:
            expert_ids_seen.update(str(k) for k in img_preds.keys())
        expert_ids = sorted(expert_ids_seen)
        self.expert_ids_ = expert_ids

        feature_names: list[str] | None = None
        for img_preds, gt in zip(val_preds, val_gts):
            _, by_model = normalize_model_preds(img_preds)
            clusters = cluster_predictions(
                by_model,
                iou_threshold=self.iou_threshold,
                algorithm=self.matching_algorithm,
                use_mask=self.use_mask_iou,
            )
            gt_masks = [np.asarray(m, dtype=np.float32) for m in gt.get("masks", [])]
            for cl in clusters:
                feat_dict = extract_cluster_features(
                    cl,
                    expert_ids=expert_ids,
                    boundary_width=self.boundary_width,
                )
                vec, feature_names = features_to_vector(feat_dict, feature_names=feature_names)
                mean_mask = np.mean(np.stack([i.mask for i in cl.instances], axis=0), axis=0)
                best_iou = max((mask_iou(mean_mask, gm) for gm in gt_masks), default=0.0)
                is_tp = 1 if best_iou >= self.iou_threshold else 0
                rows.append(vec)
                targets.append(is_tp)

        if len(rows) < 2 or len(set(targets)) < 2:
            # Insufficient class diversity to train a binary classifier; keep fallback scorer
            self.is_fitted_ = False
            return self

        X = np.stack(rows, axis=0)
        y = np.array(targets, dtype=np.int32)
        clf = HistGradientBoostingClassifier(
            max_iter=50,
            max_depth=4,
            min_samples_leaf=2,
            random_state=self.random_state,
        )
        clf.fit(X, y)
        self.classifier_ = clf
        self.feature_names_ = feature_names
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
        expert_ids = self.expert_ids_ if self.expert_ids_ is not None else sorted(by_model.keys())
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

            if self.is_fitted_ and self.classifier_ is not None and self.feature_names_ is not None:
                feat_dict = extract_cluster_features(
                    cl,
                    expert_ids=expert_ids,
                    boundary_width=self.boundary_width,
                )
                vec, _ = features_to_vector(feat_dict, feature_names=self.feature_names_)
                proba = self.classifier_.predict_proba(vec[None, :])[0]
                score = float(np.clip(proba[1], 0.0, 1.0))
            else:
                mean_s = float(np.mean([i.score for i in cl.instances]))
                score = float(np.clip(mean_s * (n_votes / max(len(expert_ids), 1)), 0.0, 1.0))

            if score < self.score_threshold:
                continue

            out_boxes.append([float(v) for v in mean_box])
            out_labels.append(int(cl.instances[0].label))
            out_scores.append(score)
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
                "is_fitted": self.is_fitted_,
                "score_threshold": self.score_threshold,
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
