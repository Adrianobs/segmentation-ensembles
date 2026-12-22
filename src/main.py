"""Unified CLI orchestrator for Semantic & Instance Segmentation."""

from __future__ import annotations

import argparse
import tempfile
from pathlib import Path

import cv2
import numpy as np

from .config import PipelineConfig, load_config
from .instance.pipeline import (
    infer_instance_model,
    run_instance_contribution,
    run_instance_ensembles,
    run_instance_uncertainty,
    train_instance_model,
)
from .reporting.html_report import generate_html_reports
from .semantic.pipeline import (
    infer_semantic_model,
    run_contribution,
    run_ensembles,
    train_semantic_model,
)
from .shared.evaluator import evaluate_instance_predictions, evaluate_semantic_predictions
from .shared.io_utils import ensure_dir, resolve_split_dirs, set_seed

def _create_synthetic_dataset(root: Path, n_train: int = 2, n_val: int = 2, n_test: int = 2, size: int = 64) -> None:
    """Create a minimal synthetic dataset with native integer instance masks (0=bg, 1..K=nuclei)."""
    rng = np.random.default_rng(42)
    for split, n in [("train", n_train), ("val", n_val), ("test", n_test)]:
        img_dir = ensure_dir(root / split / "images")
        msk_dir = ensure_dir(root / split / "masks")
        for i in range(n):
            img = rng.integers(20, 220, size=(size, size, 3), dtype=np.uint8)
            mask = np.zeros((size, size), dtype=np.uint8)
            cv2.circle(mask, (size // 3, size // 3), size // 8, 1, -1)
            cv2.circle(mask, (2 * size // 3, 2 * size // 3), size // 8, 2, -1)
            cv2.imwrite(str(img_dir / f"sample_{i}.png"), img)
            cv2.imwrite(str(msk_dir / f"sample_{i}.png"), mask)

def run_pipeline(
    cfg: PipelineConfig,
    task: str,
    ops: list[str],
    models_filter: list[str] | None = None,
    dry_run: bool = False,
) -> None:
    """Execute requested tasks and operations."""
    set_seed(cfg.seed)
    print(
        f"[PIPELINE] task={task} | dataset={cfg.dataset} | ops={ops} | dry_run={dry_run}",
        flush=True,
    )

    if task in ("semantic", "both"):
        encoders = cfg.semantic.get("smp_encoders", ["resnet50"])
        decoders = cfg.semantic.get("decoders", ["Unet"])
        configured_models = cfg.semantic.get("models") or []
        channels_list = cfg.training.get("in_channels", [3])

        if models_filter:
            explicit_pairs = [tuple(m.split("__", 1)) for m in models_filter if "__" in m]
            if explicit_pairs:
                pairs = [(dec, enc) for dec, enc in explicit_pairs]
            else:
                encoders = [e for e in encoders if e in models_filter] or encoders
                pairs = [(dec, enc) for enc in encoders for dec in decoders]
        elif configured_models:
            pairs = [tuple(m.split("__", 1)) for m in configured_models if "__" in m]
        else:
            pairs = [(dec, enc) for enc in encoders for dec in decoders]

        if dry_run:
            pairs = [pairs[0]]
            channels_list = [3]

        run_names: list[str] = []
        for dec, enc in pairs:
            for ch in channels_list:
                rname = f"{dec}__{enc}__{ch}ch"
                run_names.append(rname)
                if "train" in ops or "continue_train" in ops:
                    train_semantic_model(
                        cfg, enc, dec, in_channels=ch,
                        continue_train=("continue_train" in ops),
                        dry_run=dry_run,
                    )
                if "inference" in ops:
                    infer_semantic_model(cfg, enc, dec, in_channels=ch, dry_run=dry_run)

        if "ensembles" in ops:
            if len(run_names) >= 2:
                print(f"[ENSEMBLES] Combinando {len(run_names)} modelos: {run_names}", flush=True)
                run_ensembles(cfg, run_names)
            else:
                print(f"[ENSEMBLES] Ignorado (necessário >= 2 modelos, encontrados {len(run_names)})", flush=True)

        if "contribution" in ops:
            if len(run_names) >= 2:
                print(f"[CONTRIBUTION] Calculando contribuição de {len(run_names)} modelos", flush=True)
                run_contribution(cfg, run_names)

        if "evaluate" in ops:
            _, gt_dir = resolve_split_dirs(cfg.dataset_dir, "test")
            if gt_dir.exists():
                pred_dirs = {
                    rname: cfg.semantic_outputs_dir / cfg.dataset / cfg.resolution / rname / "test" / "masks"
                    for rname in run_names
                    if (cfg.semantic_outputs_dir / cfg.dataset / cfg.resolution / rname / "test" / "masks").exists()
                }
                if pred_dirs:
                    print(f"[EVALUATE SEMANTIC] Avaliando {len(pred_dirs)} modelos em {gt_dir}", flush=True)
                    p_sum, _ = evaluate_semantic_predictions(gt_dir, pred_dirs, cfg.analysis_dir, prefix="models")
                    print(f"[EVALUATE SEMANTIC DONE] Salvo em {p_sum}", flush=True)

                ens_dirs = {
                    m: cfg.ensembles_dir / cfg.dataset / cfg.resolution / m / "test" / "masks"
                    for m in cfg.ensembles.get("methods", ["uniform"])
                    if (cfg.ensembles_dir / cfg.dataset / cfg.resolution / m / "test" / "masks").exists()
                }
                if ens_dirs:
                    print(f"[EVALUATE ENSEMBLES] Avaliando {len(ens_dirs)} ensembles em {gt_dir}", flush=True)
                    p_ens, _ = evaluate_semantic_predictions(gt_dir, ens_dirs, cfg.analysis_dir, prefix="ensembles")
                    print(f"[EVALUATE ENSEMBLES DONE] Salvo em {p_ens}", flush=True)

    if task in ("instance", "both"):
        backbones = cfg.instance.get("backbones", ["resnet18"])
        if dry_run:
            backbones = [backbones[0]]
        if models_filter:
            backbones = [b for b in backbones if b in models_filter] or backbones

        inst_run_names: list[str] = []
        for bb in backbones:
            rname = f"maskrcnn__{bb}"
            inst_run_names.append(rname)
            if "train" in ops or "continue_train" in ops or "continue_training" in ops:
                train_instance_model(
                    cfg, bb,
                    continue_train=("continue_train" in ops or "continue_training" in ops),
                    dry_run=dry_run,
                )
            if "inference" in ops:
                infer_instance_model(cfg, bb, dry_run=dry_run)

        if "ensembles" in ops:
            if len(inst_run_names) >= 2:
                print(f"[INSTANCE ENSEMBLES] Combinando {len(inst_run_names)} modelos: {inst_run_names}", flush=True)
                run_instance_ensembles(cfg, inst_run_names)
            else:
                print(
                    f"[INSTANCE ENSEMBLES] Ignorado (necessário >= 2 modelos, encontrados {len(inst_run_names)})",
                    flush=True,
                )

        if "contribution" in ops:
            if len(inst_run_names) >= 2:
                print(f"[INSTANCE CONTRIBUTION] Calculando contribuição de {len(inst_run_names)} modelos", flush=True)
                run_instance_contribution(cfg, inst_run_names)

        if "uncertainty" in ops:
            if len(inst_run_names) >= 2:
                print(f"[INSTANCE UNCERTAINTY] Calculando incerteza de {len(inst_run_names)} modelos", flush=True)
                run_instance_uncertainty(cfg, inst_run_names)

        if "evaluate" in ops or "evaluate_models" in ops:
            _, gt_dir = resolve_split_dirs(cfg.dataset_dir, "test")
            if gt_dir.exists():
                inst_pred_dirs = {
                    rname: cfg.instance_outputs_dir / cfg.dataset / cfg.resolution / rname / "test" / "instance_masks"
                    for rname in inst_run_names
                    if (cfg.instance_outputs_dir / cfg.dataset / cfg.resolution / rname / "test" / "instance_masks").exists()
                }
                if inst_pred_dirs:
                    print(f"[EVALUATE INSTANCE] Avaliando {len(inst_pred_dirs)} modelos em {gt_dir}", flush=True)
                    p_sum, _ = evaluate_instance_predictions(gt_dir, inst_pred_dirs, cfg.analysis_dir)
                    print(f"[EVALUATE INSTANCE DONE] Salvo em {p_sum}", flush=True)

        if "evaluate" in ops or "evaluate_ensembles" in ops:
            _, gt_dir = resolve_split_dirs(cfg.dataset_dir, "test")
            if gt_dir.exists():
                ens_root = cfg.instance_outputs_dir / cfg.dataset / cfg.resolution / "ensembles"
                if ens_root.exists():
                    inst_ens_dirs = {
                        p.name: p / "test" / "instance_masks"
                        for p in sorted(ens_root.iterdir())
                        if p.is_dir() and (p / "test" / "instance_masks").exists()
                    }
                    if inst_ens_dirs:
                        print(
                            f"[EVALUATE INSTANCE ENSEMBLES] Avaliando {len(inst_ens_dirs)} ensembles em {gt_dir}",
                            flush=True,
                        )
                        p_ens, _ = evaluate_instance_predictions(
                            gt_dir, inst_ens_dirs, cfg.analysis_dir, prefix="instance_ensembles"
                        )
                        print(f"[EVALUATE INSTANCE ENSEMBLES DONE] Salvo em {p_ens}", flush=True)

    if "report" in ops:
        print(f"[REPORT] Gerando relatórios HTML somente-leitura em {cfg.analysis_dir}", flush=True)
        reports = generate_html_reports(cfg.analysis_dir, cfg.weights_dir)
        print(f"[REPORT DONE] Relatórios gerados: { {k: str(v) for k, v in reports.items()} }", flush=True)

def main() -> None:
    parser = argparse.ArgumentParser(description="Unified Segmentation Framework CLI")
    parser.add_argument("--task", choices=["semantic", "instance", "both"], required=True)
    parser.add_argument("--ops", type=str, default=None, help="Comma-separated ops (defaults to config YAML)")
    parser.add_argument("--dataset", type=str, default=None, help="Dataset name (defaults to config YAML)")
    parser.add_argument("--models", type=str, default=None, help="Comma-separated model/backbone filter (defaults to config YAML)")
    parser.add_argument("--config", type=str, default=None, help="Path to YAML config")
    parser.add_argument("--dry-run", action="store_true", help="Run fast synthetic end-to-end validation")
    args = parser.parse_args()

    cfg = load_config(args.config)
    if args.dataset:
        target_datasets = [d.strip() for d in args.dataset.split(",") if d.strip()]
    else:
        target_datasets = list(cfg.datasets) if cfg.datasets else [cfg.dataset]

    raw_ops = [o.strip() for o in args.ops.split(",") if o.strip()] if args.ops else list(cfg.ops)
    op_aliases = {"infer": "inference", "eval": "evaluate", "continue_training": "continue_train"}
    ops = [op_aliases.get(o, o) for o in raw_ops]
    models_filter = [m.strip() for m in args.models.split(",") if m.strip()] if args.models else None

    if args.dry_run:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            cfg.base_dir = tmp_path
            cfg.dataset = "synthetic_dry_run"
            cfg.resolution = "64x64"
            _create_synthetic_dataset(cfg.dataset_dir)
            run_pipeline(cfg, task=args.task, ops=ops, models_filter=models_filter, dry_run=True)
    else:
        for ds_name in target_datasets:
            cfg.dataset = ds_name
            run_pipeline(cfg, task=args.task, ops=ops, models_filter=models_filter, dry_run=False)

if __name__ == "__main__":
    main()
