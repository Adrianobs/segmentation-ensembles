"""Lightweight architectural boundary checks."""

from __future__ import annotations

import ast
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
REQUIRED_SCHEMAS = (
    "config.schema.json",
    "instance_prediction.schema.json",
    "ensemble_result.schema.json",
)
FORBIDDEN_IMPORTS = {
    "semantic": ("src.instance", "instance"),
    "instance": ("src.semantic", "semantic"),
    "shared": ("src.semantic", "src.instance", "semantic", "instance"),
}


def _resolve_relative_module(py_file: Path, node: ast.ImportFrom) -> str:
    """Resolve a relative ImportFrom node to a dotted module path relative to REPO_ROOT."""
    base_parts = list(py_file.relative_to(REPO_ROOT).parent.parts)
    if node.level > 1:
        trim = node.level - 1
        base_parts = base_parts[:-trim] if trim <= len(base_parts) else []
    if node.module:
        base_parts.extend(node.module.split("."))
    return ".".join(base_parts)


def _is_forbidden(target: str, forbidden: tuple[str, ...]) -> bool:
    return any(target == p or target.startswith(f"{p}.") for p in forbidden)


def _check_imports(domain: str, forbidden: tuple[str, ...]) -> list[str]:
    errors: list[str] = []
    domain_dir = REPO_ROOT / "src" / domain
    if not domain_dir.exists():
        return [f"Missing directory: src/{domain}"]
    for py_file in domain_dir.rglob("*.py"):
        tree = ast.parse(py_file.read_text(encoding="utf-8"), filename=str(py_file))
        rel = py_file.relative_to(REPO_ROOT)
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    if _is_forbidden(alias.name, forbidden):
                        errors.append(f"{rel}:{node.lineno}: forbidden import '{alias.name}'")
            elif isinstance(node, ast.ImportFrom):
                target = (
                    _resolve_relative_module(py_file, node)
                    if node.level > 0
                    else (node.module or "")
                )
                if target and _is_forbidden(target, forbidden):
                    errors.append(f"{rel}:{node.lineno}: forbidden from-import '{target}'")
    return errors


def main() -> int:
    errors: list[str] = []
    for schema in REQUIRED_SCHEMAS:
        if not (REPO_ROOT / "schemas" / schema).exists():
            errors.append(f"Missing schema: schemas/{schema}")
    for domain, forbidden in FORBIDDEN_IMPORTS.items():
        errors.extend(_check_imports(domain, forbidden))

    if (REPO_ROOT / "src" / "tests").exists():
        errors.append("Legacy directory must not exist: src/tests")

    specs_dir = REPO_ROOT / "specs"
    if specs_dir.exists():
        extra_specs = sorted(p.name for p in specs_dir.iterdir() if p.name != "capacidades")
        if extra_specs:
            errors.append(
                f"Unexpected entries in specs/ root (only 'capacidades/' allowed): {', '.join(extra_specs)}"
            )

    if errors:
        print("FAIL check_architecture:")
        for err in errors:
            print(f"  - {err}")
        return 1
    print("OK check_architecture: all boundaries and schemas valid.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
