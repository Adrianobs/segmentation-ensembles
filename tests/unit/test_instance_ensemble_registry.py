"""Unit tests for instance ensemble registry, factory, and unregister helpers."""

from __future__ import annotations

import pytest

from src.instance.ensembles import (
    InstanceEnsembleStrategy,
    InstancePrediction,
    build_instance_ensemble,
    list_instance_ensembles,
    register_instance_ensemble,
    unregister_instance_ensemble,
)


def test_builtin_strategies_are_registered() -> None:
    registered = set(list_instance_ensembles())
    expected = {
        "noop",
        "instance_baseline_mean",
        "instance_softmax_gate",
        "instance_boundary_aware_fusion",
        "instance_meta_boosting_scorer",
        "instance_hard_example_reweight",
    }
    assert expected.issubset(registered)


def test_register_build_and_unregister_custom_strategy() -> None:
    name = "tmp_custom_test_strategy"

    @register_instance_ensemble(name)
    class DummyStrategy(InstanceEnsembleStrategy):
        def fuse(self, predictions: list[InstancePrediction], **kwargs: object) -> InstancePrediction:
            return predictions[0]

    try:
        assert name in list_instance_ensembles()
        instance = build_instance_ensemble(name)
        assert isinstance(instance, DummyStrategy)
        assert instance.name == name
    finally:
        assert unregister_instance_ensemble(name) is True
        assert unregister_instance_ensemble(name) is False
        assert name not in list_instance_ensembles()


def test_build_unknown_strategy_raises() -> None:
    with pytest.raises(ValueError, match="Unknown instance ensemble method"):
        build_instance_ensemble("does_not_exist_xyz")
