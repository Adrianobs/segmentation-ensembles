"""Base contract for instance segmentation ensemble strategies."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any

import numpy as np


@dataclass
class InstancePrediction:
    """Standard per-model, per-image prediction aligned with instance_prediction.schema.json."""

    image_id: str
    model_id: str
    boxes: list[list[float]] = field(default_factory=list)
    labels: list[int] = field(default_factory=list)
    scores: list[float] = field(default_factory=list)
    masks: list[Any] = field(default_factory=list)
    metadata: dict[str, Any] = field(default_factory=dict)

    def validate(self) -> None:
        n = len(self.boxes)
        if not (len(self.labels) == n and len(self.scores) == n and len(self.masks) == n):
            raise ValueError(
                f"Misaligned instance fields for {self.image_id}/{self.model_id}: "
                f"boxes={n}, labels={len(self.labels)}, scores={len(self.scores)}, masks={len(self.masks)}"
            )
        for score in self.scores:
            if not (0.0 <= float(score) <= 1.0):
                raise ValueError(f"Score out of [0, 1] range: {score}")

    def to_dict(self) -> dict[str, Any]:
        """Serialize prediction to a plain dictionary."""
        return {
            "image_id": self.image_id,
            "model_id": self.model_id,
            "boxes": [list(b) for b in self.boxes],
            "labels": [int(l) for l in self.labels],
            "scores": [float(s) for s in self.scores],
            "masks": [
                np.asarray(m, dtype=np.float32) if not isinstance(m, np.ndarray) else m.astype(np.float32, copy=False)
                for m in self.masks
            ],
            "metadata": dict(self.metadata),
        }


class InstanceEnsembleStrategy(ABC):
    """Abstract interface for fusing predictions from multiple instance detectors/segmenters."""

    name: str = "base"

    def fit(
        self,
        val_preds: list[dict[str, dict[str, Any]]] | Any,
        val_gts: list[dict[str, Any]] | Any,
    ) -> InstanceEnsembleStrategy:
        """Optional fitting step on validation split only (no-op by default)."""
        return self

    def predict(
        self,
        model_preds: dict[str, dict[str, Any]] | list[InstancePrediction],
    ) -> dict[str, Any]:
        """Fuse predictions from multiple experts into an ensemble result dict."""
        if isinstance(model_preds, dict):
            preds = [
                InstancePrediction(
                    image_id=str(p.get("image_id", "unknown")),
                    model_id=str(model_id),
                    boxes=list(p.get("boxes", [])),
                    labels=list(p.get("labels", [])),
                    scores=list(p.get("scores", [])),
                    masks=list(p.get("masks", [])),
                    metadata=dict(p.get("metadata", {})),
                )
                for model_id, p in model_preds.items()
            ]
        else:
            preds = list(model_preds)
        return self.fuse(preds).to_dict()

    @abstractmethod
    def fuse(
        self,
        predictions: list[InstancePrediction],
        **kwargs: Any,
    ) -> InstancePrediction:
        """Fuse a non-empty list of predictions for the same image_id."""
