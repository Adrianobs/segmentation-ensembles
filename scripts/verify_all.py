"""Unified verification script with concise output for token efficiency."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]


def _run(label: str, cmd: list[str]) -> bool:
    result = subprocess.run(cmd, cwd=REPO_ROOT, capture_output=True, text=True)
    if result.returncode == 0:
        last = (result.stdout.strip().splitlines() or ["OK"])[-1]
        print(f"[PASS] {label}: {last}")
        return True
    print(f"[FAIL] {label} (exit {result.returncode})")
    if result.stdout.strip():
        print(result.stdout.strip())
    if result.stderr.strip():
        print(result.stderr.strip())
    return False


def _validate_schemas() -> bool:
    schemas_dir = REPO_ROOT / "schemas"
    files = sorted(schemas_dir.glob("*.json"))
    if not files:
        print("[FAIL] schemas: no .json files found")
        return False

    loaded_schemas: dict[str, dict] = {}
    for path in files:
        try:
            loaded_schemas[path.name] = json.loads(path.read_text(encoding="utf-8"))
        except json.JSONDecodeError as exc:
            print(f"[FAIL] schemas/{path.name}: {exc}")
            return False

    try:
        import jsonschema  # type: ignore
    except ImportError:
        print(f"[PASS] schemas: {len(files)} JSON schemas parsed (jsonschema not installed).")
        return True

    for name, schema in loaded_schemas.items():
        try:
            jsonschema.Draft202012Validator.check_schema(schema)
        except jsonschema.SchemaError as exc:
            print(f"[FAIL] schemas/{name} invalid schema: {exc.message}")
            return False

    config_path = REPO_ROOT / "config.yaml"
    config_schema = loaded_schemas.get("config.schema.json")
    if config_path.exists() and config_schema is not None:
        try:
            import yaml  # type: ignore
        except ImportError:
            print(f"[PASS] schemas: {len(files)} valid (pyyaml not installed; skipped config.yaml check).")
            return True
        config_data = yaml.safe_load(config_path.read_text(encoding="utf-8"))
        try:
            jsonschema.validate(instance=config_data, schema=config_schema)
        except jsonschema.ValidationError as exc:
            print(f"[FAIL] config.yaml vs config.schema.json: {exc.message}")
            return False
        print(f"[PASS] schemas: {len(files)} valid + config.yaml conforms.")
        return True

    print(f"[PASS] schemas: {len(files)} JSON schemas valid.")
    return True


def main() -> int:
    ok = True
    ok = _run("architecture", [sys.executable, "scripts/check_architecture.py"]) and ok
    ok = _validate_schemas() and ok
    ok = _run("pytest-unit", [sys.executable, "-m", "pytest", "-q", "tests/unit"]) and ok
    ok = _run("pytest-integration", [sys.executable, "-m", "pytest", "-q", "tests/integration"]) and ok
    if (REPO_ROOT / "tests" / "e2e").exists():
        ok = _run("pytest-e2e", [sys.executable, "-m", "pytest", "-q", "tests/e2e"]) and ok
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
