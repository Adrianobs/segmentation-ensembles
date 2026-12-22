"""Instance segmentation pipeline: train, continue_train, inference, evaluate."""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader
from tqdm import tqdm

from ..config import PipelineConfig
from ..shared.datasets import NucleiDataset, collate_detection
from ..shared.evaluator import evaluate_instance_predictions
from ..shared.io_utils import (
    atomic_write_csv,
    cleanup_gpu,
    ensure_dir,
    load_checkpoint,
    resolve_split_dirs,
    save_checkpoint,
    set_seed,
)
from .ensembles import build_instance_ensemble
from .ensembles.base import InstancePrediction
from .models import build_mask_rcnn

def train_instance_model(
    cfg: PipelineConfig,
    backbone: str,
    continue_train: bool = False,
    dry_run: bool = False,
) -> Path:
    """Train or resume Mask R-CNN on native integer masks."""
    set_seed(cfg.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    run_name = f"maskrcnn__{backbone}"
    ckpt_path = cfg.weights_dir / cfg.dataset / cfg.resolution / "instance" / f"{run_name}.pth"
    hist_path = cfg.analysis_dir / f"history@{run_name}.csv"

    tr_img, tr_msk = resolve_split_dirs(cfg.dataset_dir, "train")
    train_ds = NucleiDataset(
        tr_img,
        tr_msk,
    )
    batch_size = 2 if dry_run else int(cfg.instance.get("batch_size", cfg.training.get("batch_size", 4)))
    epochs = 1 if dry_run else int(cfg.instance.get("epochs", cfg.training.get("epochs", 50)))
    lr = float(cfg.instance.get("lr", cfg.training.get("lr", 3e-4)))

    loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, num_workers=0, collate_fn=collate_detection)
    model = build_mask_rcnn(
        backbone_name=backbone,
        num_classes=int(cfg.instance.get("num_classes", 2)),
        pretrained=not dry_run,
    ).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr)

    history: list[dict[str, float]] = []
    start_epoch = 1

    if continue_train and ckpt_path.exists():
        ckpt = load_checkpoint(ckpt_path, map_location=device)
        model.load_state_dict(ckpt["model_state_dict"])
        optimizer.load_state_dict(ckpt["optimizer_state_dict"])
        history = ckpt.get("history", [])
        start_epoch = len(history) + 1

    print(
        f"[INSTANCE TRAIN] {run_name} | device={device} | epochs={epochs} | train={len(train_ds)}",
        flush=True,
    )
    model.train()
    epoch_bar = tqdm(range(start_epoch, start_epoch + epochs), desc=f"Train {run_name}", unit="epoch")
    for epoch in epoch_bar:
        total_loss = 0.0
        n_batches = 0
        for images, targets in tqdm(loader, desc=f"Epoch {epoch}", leave=False, unit="batch"):
            imgs_dev = [img.to(device) for img in images]
            tgts_dev = [
                {k: (v.to(device) if isinstance(v, torch.Tensor) else v) for k, v in t.items() if k != "image_name"}
                for t in targets
            ]
            optimizer.zero_grad(set_to_none=True)
            loss_dict = model(imgs_dev, tgts_dev)
            loss = sum(loss for loss in loss_dict.values())
            loss.backward()
            optimizer.step()
            total_loss += float(loss.item())
            n_batches += 1

        avg_loss = total_loss / max(1, n_batches)
        history.append({"epoch": epoch, "train_loss": avg_loss})
        epoch_bar.set_postfix(train_loss=f"{avg_loss:.4f}")
        save_checkpoint(
            {
                "model_state_dict": model.state_dict(),
                "optimizer_state_dict": optimizer.state_dict(),
                "history": history,
                "run_name": run_name,
            },
            ckpt_path,
        )

    atomic_write_csv(pd.DataFrame(history), hist_path)
    print(f"[INSTANCE TRAIN DONE] {run_name} -> ckpt={ckpt_path}", flush=True)
    cleanup_gpu()
    return ckpt_path

def infer_instance_model(
    cfg: PipelineConfig,
    backbone: str,
    dry_run: bool = False,
    splits: list[str] | None = None,
) -> dict[str, Path]:
    """Run Mask R-CNN inference on configured splits and save integer masks isolated per split."""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    run_name = f"maskrcnn__{backbone}"
    ckpt_path = cfg.weights_dir / cfg.dataset / cfg.resolution / "instance" / f"{run_name}.pth"

    model = build_mask_rcnn(
        backbone_name=backbone,
        num_classes=int(cfg.instance.get("num_classes", 2)),
        pretrained=False,
    ).to(device)
    if ckpt_path.exists():
        ckpt = load_checkpoint(ckpt_path, map_location=device)
        model.load_state_dict(ckpt["model_state_dict"])
    model.eval()

    target_splits = list(splits) if splits is not None else cfg.get_inference_splits("instance")
    score_thresh = float(cfg.instance.get("score_threshold", 0.5))
    out_root = cfg.instance_outputs_dir / cfg.dataset / cfg.resolution / run_name
    inst_dirs: dict[str, Path] = {}

    with torch.no_grad():
        for split in target_splits:
            sp_img, sp_msk = resolve_split_dirs(cfg.dataset_dir, split)
            if not sp_img.exists():
                continue
            ds = NucleiDataset(sp_img, sp_msk)
            inst_dir = ensure_dir(out_root / split / "instance_masks")

            print(f"[INSTANCE INFER] {run_name} | split={split} | {len(ds)} imagens", flush=True)
            for img_t, tgt in tqdm(ds, desc=f"Infer {run_name} [{split}]", unit="img"):
                name = tgt["image_name"]
                stem = Path(name).stem
                out = model([img_t.to(device)])[0]
                h, w = img_t.shape[-2:]
                inst_mask = np.zeros((h, w), dtype=np.int32)

                scores = out["scores"].cpu().numpy()
                masks = out["masks"].cpu().numpy()  # (N, 1, H, W)
                oid = 1
                for s, m in zip(scores, masks):
                    if s >= score_thresh:
                        bw = m[0] >= 0.5
                        if bw.any():
                            inst_mask[bw] = oid
                            oid += 1

                np.save(inst_dir / f"{stem}.npy", inst_mask)
                cv2.imwrite(str(inst_dir / f"{stem}.png"), inst_mask.astype(np.uint16))

            inst_dirs[split] = inst_dir

    cleanup_gpu()
    return inst_dirs


def _load_instance_mask(path: Path) -> np.ndarray:
    """Load an integer instance mask from .npy or .png."""
    if path.suffix == ".npy":
        return np.load(path).astype(np.int32)
    mask = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
    if mask is None:
        raise FileNotFoundError(f"Could not read instance mask: {path}")
    return mask.astype(np.int32)


def _mask_to_prediction(inst_mask: np.ndarray, image_id: str, model_id: str, default_score: float = 0.8) -> InstancePrediction:
    """Convert an integer instance mask (0=bg, 1..K=instances) into an InstancePrediction."""
    boxes: list[list[float]] = []
    labels: list[int] = []
    scores: list[float] = []
    masks: list[np.ndarray] = []
    clamped_score = float(np.clip(default_score, 0.0, 1.0))
    for oid in np.unique(inst_mask):
        if oid <= 0:
            continue
        bw = (inst_mask == oid)
        ys, xs = np.where(bw)
        if ys.size == 0:
            continue
        boxes.append([float(xs.min()), float(ys.min()), float(xs.max() + 1), float(ys.max() + 1)])
        labels.append(1)
        scores.append(clamped_score)
        masks.append(bw.astype(np.float32))
    pred = InstancePrediction(
        image_id=image_id,
        model_id=model_id,
        boxes=boxes,
        labels=labels,
        scores=scores,
        masks=masks,
    )
    pred.validate()
    return pred


def _prediction_to_mask(pred: dict[str, object], shape: tuple[int, int], score_threshold: float = 0.5) -> np.ndarray:
    """Convert an ensemble prediction dict back into an int32 instance mask."""
    h, w = shape
    inst_mask = np.zeros((h, w), dtype=np.int32)
    masks = pred.get("masks", []) or []
    scores = pred.get("scores", []) or []
    oid = 1
    for score, mask in zip(scores, masks):
        if float(score) < score_threshold:
            continue
        arr = np.asarray(mask, dtype=np.float32)
        if arr.ndim == 3:
            arr = arr[0]
        bw = arr >= 0.5
        if bw.any():
            inst_mask[bw] = oid
            oid += 1
    return inst_mask


def _collect_instance_mask_files(
    cfg: PipelineConfig,
    run_names: list[str],
    split: str = "test",
) -> tuple[dict[str, Path], list[str]]:
    """Collect model instance_masks directories and common image stems for a given split."""
    model_dirs: dict[str, Path] = {}
    stem_sets: list[set[str]] = []
    for rname in run_names:
        mdir = cfg.instance_outputs_dir / cfg.dataset / cfg.resolution / rname / split / "instance_masks"
        if mdir.exists():
            npy_stems = {p.stem for p in mdir.glob("*.npy")}
            stems = npy_stems or {p.stem for p in mdir.glob("*.png")}
            if stems:
                model_dirs[rname] = mdir
                stem_sets.append(stems)
    if not stem_sets:
        return model_dirs, []
    common_stems = sorted(set.intersection(*stem_sets))
    return model_dirs, common_stems


def run_instance_ensembles(
    cfg: PipelineConfig,
    run_names: list[str],
    splits: list[str] | None = None,
) -> dict[str, dict[str, Path]]:
    """Run all enabled instance ensemble strategies across configured splits.

    Scientific integrity: any strategy exposing `fit()` is fitted EXCLUSIVELY on
    the `val` split (if available), never on `train` or `test`.
    """
    ens_cfg = cfg.instance.get("ensembles", {}) or {}
    methods_cfg = ens_cfg.get("methods", {}) or {}
    score_threshold = float(ens_cfg.get("score_threshold", cfg.instance.get("score_threshold", 0.5)))
    target_splits = list(splits) if splits is not None else cfg.get_inference_splits("instance_ensembles")

    val_model_dirs, val_stems = _collect_instance_mask_files(cfg, run_names, split="val")
    val_gt_dir = resolve_split_dirs(cfg.dataset_dir, "val")[1]

    def _load_split_preds(model_dirs: dict[str, Path], stem: str) -> tuple[list[InstancePrediction], tuple[int, int]]:
        preds: list[InstancePrediction] = []
        shape: tuple[int, int] | None = None
        for rname, mdir in model_dirs.items():
            mpath = mdir / f"{stem}.npy"
            if not mpath.exists():
                mpath = mdir / f"{stem}.png"
            inst_mask = _load_instance_mask(mpath)
            shape = (inst_mask.shape[0], inst_mask.shape[1])
            preds.append(_mask_to_prediction(inst_mask, image_id=stem, model_id=rname))
        assert shape is not None
        return preds, shape

    output_dirs: dict[str, dict[str, Path]] = {}
    for method_name, raw_params in methods_cfg.items():
        if isinstance(raw_params, dict):
            if not raw_params.get("enabled", True):
                continue
            params = {k: v for k, v in raw_params.items() if k != "enabled"}
        elif isinstance(raw_params, bool):
            if not raw_params:
                continue
            params = {}
        else:
            params = {}

        strategy = build_instance_ensemble(method_name, **params)

        # Fit strictly on `val` split when the strategy supports fitting
        if callable(getattr(strategy, "fit", None)) and len(val_model_dirs) >= 2 and val_stems:
            val_preds_batch: list[list[InstancePrediction]] = []
            val_targets_batch: list[InstancePrediction] = []
            for stem in val_stems:
                gt_path = val_gt_dir / f"{stem}.png"
                if not gt_path.exists():
                    continue
                preds, _ = _load_split_preds(val_model_dirs, stem)
                gt_mask = _load_instance_mask(gt_path)
                val_preds_batch.append(preds)
                val_targets_batch.append(_mask_to_prediction(gt_mask, image_id=stem, model_id="gt"))
            if val_preds_batch:
                strategy.fit(val_preds_batch, val_targets_batch)

        method_out: dict[str, Path] = {}
        for split in target_splits:
            model_dirs, common_stems = _collect_instance_mask_files(cfg, run_names, split=split)
            if len(model_dirs) < 2 or not common_stems:
                continue
            out_dir = ensure_dir(
                cfg.instance_outputs_dir / cfg.dataset / cfg.resolution / "ensembles" / method_name / split / "instance_masks"
            )
            for stem in common_stems:
                preds, shape = _load_split_preds(model_dirs, stem)
                fused = strategy.predict(preds)
                fused_mask = _prediction_to_mask(fused, shape=shape, score_threshold=score_threshold)
                np.save(out_dir / f"{stem}.npy", fused_mask)
                cv2.imwrite(str(out_dir / f"{stem}.png"), fused_mask.astype(np.uint16))
            method_out[split] = out_dir

        if method_out:
            output_dirs[method_name] = method_out

    return output_dirs


def run_instance_contribution(cfg: PipelineConfig, run_names: list[str], split: str = "test") -> Path | None:
    """Compute per-model instance contribution summary across common test images."""
    if split != "test":
        raise ValueError(f"run_instance_contribution deve usar apenas 'test', recebido: {split!r}")
    model_dirs, common_stems = _collect_instance_mask_files(cfg, run_names, split=split)
    if len(model_dirs) < 2 or not common_stems:
        return None

    totals: dict[str, list[int]] = {m: [] for m in model_dirs}
    agreements: dict[str, list[float]] = {m: [] for m in model_dirs}

    for stem in common_stems:
        masks: dict[str, np.ndarray] = {}
        for rname, mdir in model_dirs.items():
            mpath = mdir / f"{stem}.npy"
            if not mpath.exists():
                mpath = mdir / f"{stem}.png"
            masks[rname] = _load_instance_mask(mpath)
        union_fg = np.logical_or.reduce([(m > 0) for m in masks.values()])
        union_sum = float(union_fg.sum())
        for rname, m in masks.items():
            n_inst = int(np.unique(m[m > 0]).size)
            totals[rname].append(n_inst)
            fg = m > 0
            inter = float(np.logical_and(fg, union_fg).sum())
            agreements[rname].append(inter / union_sum if union_sum > 0 else 1.0)

    rows = [
        {
            "model": rname,
            "mean_instances": float(np.mean(totals[rname])),
            "agreement_with_union": float(np.mean(agreements[rname])),
        }
        for rname in model_dirs
    ]
    out_path = cfg.analysis_dir / "instance_contribution.csv"
    atomic_write_csv(pd.DataFrame(rows), out_path)
    return out_path


def run_instance_uncertainty(cfg: PipelineConfig, run_names: list[str], split: str = "test") -> Path | None:
    """Compute inter-model disagreement/uncertainty summary across common test images."""
    if split != "test":
        raise ValueError(f"run_instance_uncertainty deve usar apenas 'test', recebido: {split!r}")
    model_dirs, common_stems = _collect_instance_mask_files(cfg, run_names, split=split)
    if len(model_dirs) < 2 or not common_stems:
        return None

    rows: list[dict[str, float | str]] = []
    for stem in common_stems:
        fg_masks: list[np.ndarray] = []
        counts: list[int] = []
        for rname, mdir in model_dirs.items():
            mpath = mdir / f"{stem}.npy"
            if not mpath.exists():
                mpath = mdir / f"{stem}.png"
            m = _load_instance_mask(mpath)
            fg_masks.append((m > 0).astype(np.float32))
            counts.append(int(np.unique(m[m > 0]).size))
        stack = np.stack(fg_masks, axis=0)
        mean_fg = stack.mean(axis=0)
        disagreement = float(np.mean(4.0 * mean_fg * (1.0 - mean_fg)))
        rows.append(
            {
                "image": stem,
                "mean_iou_disagreement": disagreement,
                "instance_count_std": float(np.std(counts)),
            }
        )

    out_path = cfg.analysis_dir / "instance_uncertainty.csv"
    atomic_write_csv(pd.DataFrame(rows), out_path)
    return out_path
