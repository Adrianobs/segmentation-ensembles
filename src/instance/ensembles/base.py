"""Base contract for instance segmentation ensemble strategies."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any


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


class InstanceEnsembleStrategy(ABC):
    """Abstract interface for fusing predictions from multiple instance detectors/segmenters."""

    name: str = "base"

    @abstractmethod
    def fuse(
        self,
        predictions: list[InstancePrediction],
        **kwargs: Any,
    ) -> InstancePrediction:
        """Fuse a non-empty list of predictions for the same image_id."""
