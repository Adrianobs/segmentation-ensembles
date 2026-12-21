"""Integration tests validating schemas and config.yaml contract."""

from __future__ import annotations

import json
from pathlib import Path

import yaml

REPO_ROOT = Path(__file__).resolve().parents[2]


def test_required_schemas_are_valid_json() -> None:
    for name in ("config.schema.json", "instance_prediction.schema.json", "ensemble_result.schema.json"):
        path = REPO_ROOT / "schemas" / name
        assert path.exists(), f"Missing schema: {path}"
        data = json.loads(path.read_text(encoding="utf-8"))
        assert "properties" in data
        assert "required" in data


def test_config_yaml_satisfies_required_keys() -> None:
    cfg = yaml.safe_load((REPO_ROOT / "config.yaml").read_text(encoding="utf-8"))
    schema = json.loads((REPO_ROOT / "schemas" / "config.schema.json").read_text(encoding="utf-8"))
    for key in schema["required"]:
        assert key in cfg, f"config.yaml missing required key: {key}"
