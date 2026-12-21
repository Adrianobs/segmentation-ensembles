"""Lightweight registry for instance ensemble strategies."""

from __future__ import annotations

from typing import Callable

from .base import InstanceEnsembleStrategy

_REGISTRY: dict[str, type[InstanceEnsembleStrategy]] = {}


def register_instance_ensemble(
    name: str,
) -> Callable[[type[InstanceEnsembleStrategy]], type[InstanceEnsembleStrategy]]:
    """Decorator to register an InstanceEnsembleStrategy subclass by name."""

    def _decorator(cls: type[InstanceEnsembleStrategy]) -> type[InstanceEnsembleStrategy]:
        if not name or not isinstance(name, str):
            raise ValueError("Instance ensemble strategy name must be a non-empty string.")
        cls.name = name
        _REGISTRY[name] = cls
        return cls

    return _decorator


def get_instance_ensemble(name: str, **init_kwargs: object) -> InstanceEnsembleStrategy:
    """Instantiate a registered instance ensemble strategy by name."""
    if name not in _REGISTRY:
        available = ", ".join(sorted(_REGISTRY)) or "<none>"
        raise ValueError(f"Unknown instance ensemble method: '{name}'. Available: {available}")
    return _REGISTRY[name](**init_kwargs)


def list_instance_ensembles() -> list[str]:
    """List all registered instance ensemble strategy names."""
    return sorted(_REGISTRY)
