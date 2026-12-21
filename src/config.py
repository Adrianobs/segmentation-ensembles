"""Central configuration loader for Unified Segmentation Framework."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml

@dataclass
class PipelineConfig:
    """Typed configuration loaded from YAML."""

    seed: int = 42
    dataset: str = "dataset_nucleos"
    resolution: str = "512x512"
    ops: list[str] = field(default_factory=lambda: ["train", "inference", "ensembles", "evaluate", "contribution", "report"])
    paths: dict[str, str] = field(default_factory=dict)
    training: dict[str, Any] = field(default_factory=dict)
    semantic: dict[str, Any] = field(default_factory=dict)
    ensembles: dict[str, Any] = field(default_factory=dict)
    instance: dict[str, Any] = field(default_factory=dict)
    base_dir: Path = field(default_factory=lambda: Path(__file__).resolve().parent.parent)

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
    return PipelineConfig(
        seed=int(raw.get("seed", 42)),
        dataset=str(raw.get("dataset", "dataset_nucleos")),
        resolution=str(raw.get("resolution", "512x512")),
        ops=list(raw.get("ops", ["train", "inference", "ensembles", "evaluate", "contribution", "report"])),
        paths=raw.get("paths", {}),
        training=raw.get("training", {}),
        semantic=raw.get("semantic", {}),
        ensembles=raw.get("ensembles", {}),
        instance=raw.get("instance", {}),
        base_dir=base_dir,
    )
