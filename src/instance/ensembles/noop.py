"""No-op stub instance ensemble strategy for wiring and contract tests."""

from __future__ import annotations

from typing import Any

from .base import InstanceEnsembleStrategy, InstancePrediction
from .registry import register_instance_ensemble


@register_instance_ensemble("noop")
class NoopInstanceEnsemble(InstanceEnsembleStrategy):
    """Returns the first model's prediction unchanged (reference stub)."""

    def fuse(
        self,
        predictions: list[InstancePrediction],
        **kwargs: Any,
    ) -> InstancePrediction:
        if not predictions:
            raise ValueError("predictions must be a non-empty list.")
        first = predictions[0]
        first.validate()
        return InstancePrediction(
            image_id=first.image_id,
            model_id=f"ensemble:{self.name}",
            boxes=list(first.boxes),
            labels=list(first.labels),
            scores=list(first.scores),
            masks=list(first.masks),
            metadata={
                "source_models": [p.model_id for p in predictions],
                "method": self.name,
            },
        )
