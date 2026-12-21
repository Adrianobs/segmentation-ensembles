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
) -> Path:
    """Run Mask R-CNN inference on test split and save integer masks, binary masks, colored masks, and overlays."""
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

    te_img, te_msk = resolve_split_dirs(cfg.dataset_dir, "test")
    test_ds = NucleiDataset(
        te_img,
        te_msk,
    )
    score_thresh = float(cfg.instance.get("score_threshold", 0.5))

    out_root = cfg.instance_outputs_dir / cfg.dataset / cfg.resolution / run_name
    inst_dir = ensure_dir(out_root / "instance_masks")

    print(f"[INSTANCE INFER] {run_name} | test={len(test_ds)} imagens", flush=True)
    with torch.no_grad():
        for img_t, tgt in tqdm(test_ds, desc=f"Infer {run_name}", unit="img"):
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

    cleanup_gpu()
    return inst_dir
