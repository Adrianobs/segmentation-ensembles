"""Central configuration loader for Unified Segmentation Framework."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml

VALID_SPLITS = ("train", "val", "test")
DEFAULT_INFERENCE_SPLITS = ["val", "test"]


def _normalize_splits(raw_splits: Any, fallback: list[str] | None = None) -> list[str]:
    """Validate and deduplicate split names while preserving order."""
    if raw_splits is None:
        return list(fallback if fallback is not None else DEFAULT_INFERENCE_SPLITS)
    if not isinstance(raw_splits, (list, tuple)):
        raise ValueError(f"inference_splits deve ser uma lista de splits, recebido: {type(raw_splits).__name__}")
    result: list[str] = []
    for item in raw_splits:
        s = str(item).strip()
        if s not in VALID_SPLITS:
            raise ValueError(f"Split invalido em inference_splits: {s!r}. Permitidos: {VALID_SPLITS}")
        if s not in result:
            result.append(s)
    if not result:
        raise ValueError("inference_splits nao pode ser vazio.")
    return result


@dataclass
class PipelineConfig:
    """Typed configuration loaded from YAML."""

    seed: int = 42
    dataset: str = "dataset_nucleos"
    datasets: list[str] = field(default_factory=lambda: ["dataset_nucleos"])
    resolution: str = "512x512"
    ops: list[str] = field(default_factory=lambda: ["train", "inference", "ensembles", "evaluate", "contribution", "report"])
    inference_splits: list[str] = field(default_factory=lambda: list(DEFAULT_INFERENCE_SPLITS))
    report_split: str = "test"
    paths: dict[str, str] = field(default_factory=dict)
    training: dict[str, Any] = field(default_factory=dict)
    semantic: dict[str, Any] = field(default_factory=dict)
    ensembles: dict[str, Any] = field(default_factory=dict)
    instance: dict[str, Any] = field(default_factory=dict)
    panoptic: dict[str, Any] = field(default_factory=dict)
    base_dir: Path = field(default_factory=lambda: Path(__file__).resolve().parent.parent)

    def get_inference_splits(self, scope: str = "global") -> list[str]:
        """Resolve configured inference splits for a given pipeline scope.

        Supported scopes: 'global', 'semantic', 'semantic_ensembles',
        'instance', 'instance_ensembles', 'panoptic'.
        """
        base = _normalize_splits(self.inference_splits, DEFAULT_INFERENCE_SPLITS)
        if scope == "semantic":
            return _normalize_splits(self.semantic.get("inference_splits"), base)
        if scope == "semantic_ensembles":
            sem_splits = _normalize_splits(self.semantic.get("inference_splits"), base)
            return _normalize_splits(self.ensembles.get("inference_splits"), sem_splits)
        if scope == "instance":
            return _normalize_splits(self.instance.get("inference_splits"), base)
        if scope == "instance_ensembles":
            inst_splits = _normalize_splits(self.instance.get("inference_splits"), base)
            inst_ens = self.instance.get("ensembles", {}) or {}
            return _normalize_splits(inst_ens.get("inference_splits"), inst_splits)
        if scope == "panoptic":
            return _normalize_splits(self.panoptic.get("inference_splits"), base)
        return base

    DEFAULT_PATHS = {
        "datasets_root": "datasets",
        "weights_root": "pesos_salvos",
        "semantic_outputs_root": "semantic_outputs",
        "instance_outputs_root": "instance_outputs",
        "ensembles_root": "ensembles",
        "analysis_root": "analises_resultados",
    }

    def resolve_path(self, key: str) -> Path:
        """Resolve a configured root path relative to base_dir, falling back to repo root."""
        rel = self.paths.get(key, self.DEFAULT_PATHS.get(key, key))
        p = Path(rel)
        if p.is_absolute():
            return p
        candidate = self.base_dir / p
        if candidate.exists():
            return candidate
        parent_candidate = self.base_dir.parent / p
        if parent_candidate.exists():
            return parent_candidate
        return candidate

    @property
    def dataset_dir(self) -> Path:
        root = self.resolve_path("datasets_root") / self.dataset
        res_dir = root / self.resolution
        if res_dir.exists() or not root.exists():
            return res_dir
        return root

    @property
    def weights_dir(self) -> Path:
        return self.resolve_path("weights_root")

    @property
    def semantic_outputs_dir(self) -> Path:
        return self.resolve_path("semantic_outputs_root")

    @property
    def instance_outputs_dir(self) -> Path:
        return self.resolve_path("instance_outputs_root")

    @property
    def ensembles_dir(self) -> Path:
        return self.resolve_path("ensembles_root")

    @property
    def analysis_dir(self) -> Path:
        return self.resolve_path("analysis_root") / self.dataset / self.resolution

def load_config(config_path: str | Path | None = None) -> PipelineConfig:
    """Load YAML configuration into PipelineConfig."""
    if config_path is None:
        repo_root = Path(__file__).resolve().parent.parent
        for candidate in (
            repo_root / "config.yaml",
            repo_root / "configs" / "default.yaml",
            Path("config.yaml"),
            Path("configs/default.yaml"),
        ):
            if candidate.exists():
                config_path = candidate
                break
        else:
            config_path = repo_root / "config.yaml"

    with open(config_path, "r", encoding="utf-8") as f:
        raw = yaml.safe_load(f) or {}

    cfg_resolved = Path(config_path).resolve()
    base_dir = cfg_resolved.parent.parent if cfg_resolved.parent.name == "configs" else cfg_resolved.parent
    report_split = str(raw.get("report_split", "test")).strip()
    if report_split != "test":
        raise ValueError(f"report_split deve ser exclusivamente 'test', recebido: {report_split!r}")
    inference_splits = _normalize_splits(raw.get("inference_splits"), DEFAULT_INFERENCE_SPLITS)

    raw_dataset = raw.get("dataset", "dataset_nucleos")
    if isinstance(raw_dataset, (list, tuple)):
        datasets = [str(d).strip() for d in raw_dataset if str(d).strip()]
        if not datasets:
            raise ValueError("dataset nao pode ser uma lista vazia.")
        primary_dataset = datasets[0]
    else:
        primary_dataset = str(raw_dataset).strip()
        datasets = [primary_dataset]

    return PipelineConfig(
        seed=int(raw.get("seed", 42)),
        dataset=primary_dataset,
        datasets=datasets,
        resolution=str(raw.get("resolution", "512x512")),
        ops=list(raw.get("ops", ["train", "inference", "ensembles", "evaluate", "contribution", "report"])),
        inference_splits=inference_splits,
        report_split=report_split,
        paths=raw.get("paths", {}),
        training=raw.get("training", {}),
        semantic=raw.get("semantic", {}),
        ensembles=raw.get("ensembles", {}),
        instance=raw.get("instance", {}),
        panoptic=raw.get("panoptic", {}),
        base_dir=base_dir,
    )
