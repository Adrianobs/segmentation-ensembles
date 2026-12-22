"""Semantic segmentation pipeline: train, continue_train, inference, ensembles, evaluate, contribution."""

from __future__ import annotations

from pathlib import Path
from typing import Optional

import cv2
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from tqdm import tqdm

from ..config import PipelineConfig
from ..shared.datasets import UnifiedSegmentationDataset, read_binary_mask
from ..shared.evaluator import evaluate_semantic_predictions
from ..shared.io_utils import (
    atomic_write_csv,
    cleanup_gpu,
    ensure_dir,
    list_images,
    load_checkpoint,
    resolve_split_dirs,
    save_checkpoint,
    set_seed,
)
from .ensembles import compute_uncertainty_maps, fuse_probabilities
from .models import build_semantic_model

def binarize_probability(prob: np.ndarray, mode: str = "fixed", fixed_thresh: float = 0.5) -> np.ndarray:
    """Binarize probability map [0, 1] using fixed threshold or Otsu."""
    if mode == "otsu":
        u8 = np.clip(prob * 255.0, 0, 255).astype(np.uint8)
        _, bw = cv2.threshold(u8, 0, 1, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        return bw.astype(np.uint8)
    return (prob >= fixed_thresh).astype(np.uint8)

def _run_epoch(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    optimizer: Optional[torch.optim.Optimizer],
    device: torch.device,
    use_amp: bool,
) -> float:
    is_train = optimizer is not None
    model.train(is_train)
    total_loss = 0.0
    n_batches = 0
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp and device.type == "cuda")

    with torch.set_grad_enabled(is_train):
        for x, y, _ in loader:
            x, y = x.to(device), y.to(device)
            if is_train:
                optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", enabled=use_amp and device.type == "cuda"):
                logits = model(x)
                loss = criterion(logits, y)
            if is_train:
                scaler.scale(loss).backward()
                scaler.step(optimizer)
                scaler.update()
            total_loss += float(loss.item())
            n_batches += 1

    return total_loss / max(1, n_batches)

def train_semantic_model(
    cfg: PipelineConfig,
    encoder: str,
    decoder: str,
    in_channels: int = 3,
    continue_train: bool = False,
    dry_run: bool = False,
) -> Path:
    """Train or resume a semantic segmentation model and save checkpoint + history CSV."""
    set_seed(cfg.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    run_name = f"{decoder}__{encoder}__{in_channels}ch"
    ckpt_path = cfg.weights_dir / cfg.dataset / cfg.resolution / "semantic" / f"{run_name}.pth"
    hist_path = cfg.analysis_dir / f"history@{run_name}.csv"

    img_size = 64 if dry_run else int(cfg.training.get("image_size", 512))
    tr_img, tr_msk = resolve_split_dirs(cfg.dataset_dir, "train")
    va_img, va_msk = resolve_split_dirs(cfg.dataset_dir, "val")
    train_ds = UnifiedSegmentationDataset(
        tr_img,
        tr_msk,
        in_channels=in_channels,
        augment=True,
        target_size=(img_size, img_size),
    )
    val_ds = UnifiedSegmentationDataset(
        va_img,
        va_msk,
        in_channels=in_channels,
        augment=False,
        target_size=(img_size, img_size),
    )

    batch_size = 2 if dry_run else int(cfg.training.get("batch_size", 4))
    epochs = 1 if dry_run else int(cfg.training.get("epochs", 50))
    lr = float(cfg.training.get("lr", 3e-4))
    use_amp = bool(cfg.training.get("amp", True))

    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, num_workers=0)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False, num_workers=0)

    model = build_semantic_model(
        encoder_name=encoder,
        decoder_name=decoder,
        in_channels=in_channels,
        encoder_weights=None if dry_run else "imagenet",
    ).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr)
    criterion = nn.BCEWithLogitsLoss()

    history: list[dict[str, float]] = []
    start_epoch = 1
    best_val = float("inf")

    if continue_train and ckpt_path.exists():
        ckpt = load_checkpoint(ckpt_path, map_location=device)
        model.load_state_dict(ckpt["model_state_dict"])
        optimizer.load_state_dict(ckpt["optimizer_state_dict"])
        history = ckpt.get("history", [])
        start_epoch = len(history) + 1
        best_val = float(ckpt.get("best_val_loss", float("inf")))

    print(
        f"[SEMANTIC TRAIN] {run_name} | device={device} | epochs={epochs} "
        f"| train={len(train_ds)} val={len(val_ds)} | img_size={img_size}",
        flush=True,
    )

    epoch_bar = tqdm(range(start_epoch, start_epoch + epochs), desc=f"Train {run_name}", unit="epoch")
    for epoch in epoch_bar:
        tr_loss = _run_epoch(model, train_loader, criterion, optimizer, device, use_amp)
        va_loss = _run_epoch(model, val_loader, criterion, None, device, use_amp) if len(val_ds) > 0 else tr_loss
        history.append({"epoch": epoch, "train_loss": tr_loss, "val_loss": va_loss})
        saved = ""
        if va_loss <= best_val:
            best_val = va_loss
            save_checkpoint(
                {
                    "model_state_dict": model.state_dict(),
                    "optimizer_state_dict": optimizer.state_dict(),
                    "history": history,
                    "best_val_loss": best_val,
                    "run_name": run_name,
                },
                ckpt_path,
            )
            saved = " *best"
        epoch_bar.set_postfix(train_loss=f"{tr_loss:.4f}", val_loss=f"{va_loss:.4f}{saved}")

    atomic_write_csv(pd.DataFrame(history), hist_path)
    print(f"[SEMANTIC TRAIN DONE] {run_name} -> ckpt={ckpt_path} | best_val={best_val:.4f}", flush=True)
    cleanup_gpu()
    return ckpt_path

def infer_semantic_model(
    cfg: PipelineConfig,
    encoder: str,
    decoder: str,
    in_channels: int = 3,
    dry_run: bool = False,
    splits: list[str] | None = None,
) -> dict[str, Path]:
    """Run inference on configured splits and save probability maps (.npy) and binary masks (.png) per split."""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    run_name = f"{decoder}__{encoder}__{in_channels}ch"
    ckpt_path = cfg.weights_dir / cfg.dataset / cfg.resolution / "semantic" / f"{run_name}.pth"

    model = build_semantic_model(
        encoder_name=encoder,
        decoder_name=decoder,
        in_channels=in_channels,
        encoder_weights=None,
    ).to(device)
    if ckpt_path.exists():
        ckpt = load_checkpoint(ckpt_path, map_location=device)
        model.load_state_dict(ckpt["model_state_dict"])
    model.eval()

    img_size = 64 if dry_run else int(cfg.training.get("image_size", 512))
    target_splits = list(splits) if splits is not None else cfg.get_inference_splits("semantic")
    thresh_mode = str(cfg.training.get("threshold_mode", "fixed"))
    fixed_thresh = float(cfg.training.get("fixed_threshold", 0.5))

    mask_dirs: dict[str, Path] = {}
    with torch.no_grad():
        for split in target_splits:
            sp_img, sp_msk = resolve_split_dirs(cfg.dataset_dir, split)
            if not sp_img.exists():
                continue
            ds = UnifiedSegmentationDataset(
                sp_img,
                sp_msk,
                in_channels=in_channels,
                augment=False,
                target_size=(img_size, img_size),
            )
            loader = DataLoader(ds, batch_size=1, shuffle=False, num_workers=0)

            prob_dir = ensure_dir(cfg.semantic_outputs_dir / cfg.dataset / cfg.resolution / run_name / split / "probs")
            mask_dir = ensure_dir(cfg.semantic_outputs_dir / cfg.dataset / cfg.resolution / run_name / split / "masks")

            print(f"[SEMANTIC INFER] {run_name} | split={split} | {len(ds)} imagens", flush=True)
            for x, _, names in tqdm(loader, desc=f"Infer {run_name} [{split}]", unit="img"):
                x = x.to(device)
                prob = torch.sigmoid(model(x)).squeeze(0).squeeze(0).cpu().numpy()
                name = names[0]
                stem = Path(name).stem
                gt_path = sp_msk / name
                if gt_path.exists():
                    orig_h, orig_w = read_binary_mask(gt_path).shape[:2]
                    if prob.shape != (orig_h, orig_w):
                        prob = cv2.resize(prob, (orig_w, orig_h), interpolation=cv2.INTER_LINEAR)
                np.save(prob_dir / f"{stem}.npy", prob.astype(np.float32))
                bw = binarize_probability(prob, mode=thresh_mode, fixed_thresh=fixed_thresh)
                cv2.imwrite(str(mask_dir / f"{stem}.png"), (bw * 255).astype(np.uint8))

            mask_dirs[split] = mask_dir

    cleanup_gpu()
    return mask_dirs

def run_ensembles(
    cfg: PipelineConfig,
    run_names: list[str],
    splits: list[str] | None = None,
) -> dict[str, dict[str, Path]]:
    """Fuse saved probability maps into ensembles (masks + probs) per configured split."""
    methods = cfg.ensembles.get("methods", ["uniform"])
    thresh_mode = str(cfg.training.get("threshold_mode", "fixed"))
    fixed_thresh = float(cfg.training.get("fixed_threshold", 0.5))
    target_splits = list(splits) if splits is not None else cfg.get_inference_splits("semantic_ensembles")

    ens_mask_dirs: dict[str, dict[str, Path]] = {}
    for split in target_splits:
        base_prob_dirs = [
            cfg.semantic_outputs_dir / cfg.dataset / cfg.resolution / r / split / "probs"
            for r in run_names
        ]
        existing_dirs = [d for d in base_prob_dirs if d.exists()]
        if len(existing_dirs) < 2:
            continue

        prob_files = sorted(existing_dirs[0].glob("*.npy"))
        split_out: dict[str, Path] = {}
        for method in methods:
            out_mask_dir = ensure_dir(cfg.ensembles_dir / cfg.dataset / cfg.resolution / method / split / "masks")
            out_prob_dir = ensure_dir(cfg.ensembles_dir / cfg.dataset / cfg.resolution / method / split / "probs")

            for pf in tqdm(prob_files, desc=f"Ensemble [{method}/{split}]", unit="img"):
                stack = np.stack([np.load(d / pf.name) for d in existing_dirs if (d / pf.name).exists()], axis=0)
                fused = fuse_probabilities(stack, method=method)
                np.save(out_prob_dir / pf.name, fused.astype(np.float32))
                bw = binarize_probability(fused, mode=thresh_mode, fixed_thresh=fixed_thresh)
                cv2.imwrite(str(out_mask_dir / f"{pf.stem}.png"), (bw * 255).astype(np.uint8))

            split_out[method] = out_mask_dir
        if split_out:
            ens_mask_dirs[split] = split_out

    return ens_mask_dirs

def run_contribution(cfg: PipelineConfig, run_names: list[str], split: str = "test") -> list[Path]:
    """Compute expert contribution & uncertainty CSVs from saved expert probs and ensemble masks (test split only)."""
    if split != "test":
        raise ValueError(f"run_contribution deve ser executado apenas no split 'test', recebido: {split!r}")
    methods = cfg.ensembles.get("methods", ["uniform"])
    thresh_mode = str(cfg.training.get("threshold_mode", "fixed"))
    fixed_thresh = float(cfg.training.get("fixed_threshold", 0.5))

    base_prob_dirs = [
        cfg.semantic_outputs_dir / cfg.dataset / cfg.resolution / r / split / "probs"
        for r in run_names
    ]
    existing_dirs = [d for d in base_prob_dirs if d.exists()]
    if len(existing_dirs) < 2:
        return []

    prob_files = sorted(existing_dirs[0].glob("*.npy"))
    saved_csvs: list[Path] = []

    for method in methods:
        ens_mask_dir = cfg.ensembles_dir / cfg.dataset / cfg.resolution / method / split / "masks"
        if not ens_mask_dir.exists():
            continue
        contrib_rows: list[dict[str, object]] = []
        for pf in tqdm(prob_files, desc=f"Contribution [{method}]", unit="img"):
            ens_mask_path = ens_mask_dir / f"{pf.stem}.png"
            if not ens_mask_path.exists():
                continue
            bw = read_binary_mask(ens_mask_path)
            stack = np.stack([np.load(d / pf.name) for d in existing_dirs if (d / pf.name).exists()], axis=0)
            unc = compute_uncertainty_maps(stack)
            for idx, rname in enumerate(run_names[: stack.shape[0]]):
                exp_bw = binarize_probability(stack[idx], mode=thresh_mode, fixed_thresh=fixed_thresh)
                agree = float(np.mean(exp_bw == bw))
                contrib_rows.append(
                    {
                        "image_name": f"{pf.stem}.png",
                        "expert": rname,
                        "agreement_with_ensemble": agree,
                        "mean_predictive_entropy": float(np.mean(unc["predictive_entropy"])),
                        "mean_disagreement": float(np.mean(unc["disagreement"])),
                    }
                )
        if contrib_rows:
            out_csv = atomic_write_csv(
                pd.DataFrame(contrib_rows),
                cfg.analysis_dir / f"contribution@{method}.csv",
            )
            saved_csvs.append(out_csv)

    return saved_csvs

def run_ensembles_and_contribution(
    cfg: PipelineConfig,
    run_names: list[str],
    splits: list[str] | None = None,
) -> dict[str, dict[str, Path]]:
    """Convenience wrapper: run ensembles on configured splits then contribution on test."""
    ens_mask_dirs = run_ensembles(cfg, run_names, splits=splits)
    run_contribution(cfg, run_names, split="test")
    return ens_mask_dirs
