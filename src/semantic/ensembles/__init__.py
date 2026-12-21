"""Semantic ensemble package with plugin registry and backward-compatible API."""

from .core import compute_uncertainty_maps, fuse_probabilities
from .registry import (
    get_semantic_ensemble,
    list_semantic_ensembles,
    register_semantic_ensemble,
)

__all__ = [
    "compute_uncertainty_maps",
    "fuse_probabilities",
    "get_semantic_ensemble",
    "list_semantic_ensembles",
    "register_semantic_ensemble",
]
