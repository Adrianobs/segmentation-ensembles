"""Smoke test placeholder for end-to-end pipeline verification."""

from __future__ import annotations

from pathlib import Path


def test_repo_core_layout_exists() -> None:
    root = Path(__file__).resolve().parents[2]
    for rel in (
        "config.yaml",
        "ARCHITECTURE.md",
        "schemas",
        "specs/capacidades",
        "changes/_template",
        "scripts/check_architecture.py",
        "scripts/verify_all.py",
    ):
        assert (root / rel).exists(), f"Missing expected path: {rel}"
