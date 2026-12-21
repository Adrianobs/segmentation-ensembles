"""Lightweight registry for semantic ensemble fusion strategies."""

from __future__ import annotations

from typing import Callable

import numpy as np

SemanticFusionFn = Callable[[np.ndarray], np.ndarray]

_REGISTRY: dict[str, SemanticFusionFn] = {}


def register_semantic_ensemble(name: str) -> Callable[[SemanticFusionFn], SemanticFusionFn]:
    """Decorator to register a semantic ensemble fusion strategy by name."""

    def _decorator(fn: SemanticFusionFn) -> SemanticFusionFn:
        if not name or not isinstance(name, str):
            raise ValueError("Ensemble strategy name must be a non-empty string.")
        _REGISTRY[name] = fn
        return fn

    return _decorator


def get_semantic_ensemble(name: str) -> SemanticFusionFn:
    """Return a registered semantic ensemble fusion function."""
    if name not in _REGISTRY:
        available = ", ".join(sorted(_REGISTRY)) or "<none>"
        raise ValueError(f"Unknown semantic ensemble method: '{name}'. Available: {available}")
    return _REGISTRY[name]


def list_semantic_ensembles() -> list[str]:
    """List all registered semantic ensemble method names."""
    return sorted(_REGISTRY)
