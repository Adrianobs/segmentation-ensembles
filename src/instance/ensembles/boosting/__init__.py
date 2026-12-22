"""Boosting instance ensemble strategies."""

from .hard_example_reweight import InstanceHardExampleReweight
from .meta_boosting_scorer import InstanceMetaBoostingScorer

__all__ = [
    "InstanceHardExampleReweight",
    "InstanceMetaBoostingScorer",
]
