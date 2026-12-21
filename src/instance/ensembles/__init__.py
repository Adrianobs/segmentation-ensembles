"""Instance ensemble package with base contract and plugin registry."""

from . import noop as _noop  # noqa: F401 - registers default stub strategy
from .base import InstanceEnsembleStrategy, InstancePrediction
from .registry import (
    get_instance_ensemble,
    list_instance_ensembles,
    register_instance_ensemble,
)

__all__ = [
    "InstanceEnsembleStrategy",
    "InstancePrediction",
    "get_instance_ensemble",
    "list_instance_ensembles",
    "register_instance_ensemble",
]
