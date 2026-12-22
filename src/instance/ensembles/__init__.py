"""Instance ensemble package with base contract, shared utilities, and plugin registry."""

from . import bagging as _bagging  # noqa: F401 - registers bagging strategies
from . import boosting as _boosting  # noqa: F401 - registers boosting strategies
from . import noop as _noop  # noqa: F401 - registers default stub strategy
from .base import InstanceEnsembleStrategy, InstancePrediction
from .features import compute_boundary_band, extract_cluster_features, features_to_vector, mask_entropy
from .matching import (
    CandidateInstance,
    InstanceCluster,
    box_iou,
    cluster_predictions,
    mask_iou,
    match_instances,
    normalize_model_preds,
    pairwise_iou_matrix,
)
from .registry import (
    build_instance_ensemble,
    get_instance_ensemble,
    list_instance_ensembles,
    register_instance_ensemble,
    unregister_instance_ensemble,
)

__all__ = [
    "CandidateInstance",
    "InstanceCluster",
    "InstanceEnsembleStrategy",
    "InstancePrediction",
    "box_iou",
    "build_instance_ensemble",
    "cluster_predictions",
    "compute_boundary_band",
    "extract_cluster_features",
    "features_to_vector",
    "get_instance_ensemble",
    "list_instance_ensembles",
    "mask_entropy",
    "mask_iou",
    "match_instances",
    "normalize_model_preds",
    "pairwise_iou_matrix",
    "register_instance_ensemble",
    "unregister_instance_ensemble",
]
