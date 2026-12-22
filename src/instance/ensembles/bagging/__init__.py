"""Bagging instance ensemble strategies."""

from .baseline_mean import InstanceBaselineMeanEnsemble
from .boundary_aware import InstanceBoundaryAwareFusionEnsemble
from .softmax_gate import InstanceSoftmaxGateEnsemble

__all__ = [
    "InstanceBaselineMeanEnsemble",
    "InstanceBoundaryAwareFusionEnsemble",
    "InstanceSoftmaxGateEnsemble",
]
