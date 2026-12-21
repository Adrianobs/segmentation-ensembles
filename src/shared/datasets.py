"""Datasets for semantic (2/3/5 channels + RCAug) and instance (native integer masks) segmentation."""

from __future__ import annotations

import random
from pathlib import Path
from typing import Any, Callable, Optional

import cv2
import numpy as np
import torch
from torch.utils.data import Dataset

from .io_utils import list_images

def read_rgb(path: str | Path) -> np.ndarray:
    """Read an image in RGB uint8 format (Unicode-safe on Windows)."""
    buf = np.fromfile(str(path), dtype=np.uint8)
    img = cv2.imdecode(buf, cv2.IMREAD_COLOR) if buf.size > 0 else None
    if img is None:
        raise FileNotFoundError(f"Image not found or unreadable: {path}")
    return cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

def read_binary_mask(path: str | Path) -> np.ndarray:
    """Read a mask and binarize it to {0, 1} uint8 (Unicode-safe on Windows)."""
    buf = np.fromfile(str(path), dtype=np.uint8)
    mask = cv2.imdecode(buf, cv2.IMREAD_UNCHANGED) if buf.size > 0 else None
    if mask is None:
        raise FileNotFoundError(f"Mask not found or unreadable: {path}")
    if mask.ndim == 3:
        mask = mask[..., 0]
    return (mask > 0).astype(np.uint8)

def read_instance_mask(path: str | Path) -> np.ndarray:
    """Read an instance mask preserving integer IDs (0 = background, 1..K = nuclei, Unicode-safe)."""
    buf = np.fromfile(str(path), dtype=np.uint8)
    mask = cv2.imdecode(buf, cv2.IMREAD_UNCHANGED) if buf.size > 0 else None
    if mask is None:
        raise FileNotFoundError(f"Instance mask not found or unreadable: {path}")
    if mask.ndim == 3:
        mask = mask[..., 0]
    return mask.astype(np.int32)

def build_multichannel_input(rgb: np.ndarray, in_channels: int = 3) -> np.ndarray:
    """Convert RGB uint8 image (H, W, 3) into 2, 3, or 5 normalized float32 channels (C, H, W)."""
    img_f = rgb.astype(np.float32) / 255.0
    if in_channels == 3:
        out = img_f
    elif in_channels == 2:
        # Hematoxylin/Eosin-like proxy: Red and Green channels
        out = img_f[..., :2]
    elif in_channels == 5:
        hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV).astype(np.float32) / 255.0
        # RGB + Hue + Saturation
        out = np.concatenate([img_f, hsv[..., :2]], axis=-1)
    else:
        raise ValueError(f"Unsupported in_channels={in_channels}; expected 2, 3, or 5.")
    return np.transpose(out, (2, 0, 1)).astype(np.float32)

def apply_rcaug(image: np.ndarray, mask: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Apply RCAug-style geometric and photometric augmentations to (H, W, 3) RGB and (H, W) mask."""
    if random.random() < 0.5:
        image = np.fliplr(image).copy()
        mask = np.fliplr(mask).copy()
    if random.random() < 0.5:
        image = np.flipud(image).copy()
        mask = np.flipud(mask).copy()
    k = random.randint(0, 3)
    if k > 0:
        image = np.rot90(image, k).copy()
        mask = np.rot90(mask, k).copy()
    if random.random() < 0.5:
        alpha = random.uniform(0.85, 1.15)
        beta = random.uniform(-12.0, 12.0)
        image = np.clip(image.astype(np.float32) * alpha + beta, 0, 255).astype(np.uint8)
    return image, mask

class UnifiedSegmentationDataset(Dataset):
    """Dataset for semantic segmentation supporting 2, 3, or 5 input channels and RCAug."""

    def __init__(
        self,
        images_dir: str | Path,
        masks_dir: str | Path,
        in_channels: int = 3,
        augment: bool = False,
        target_size: Optional[tuple[int, int]] = None,
    ) -> None:
        self.images = list_images(images_dir)
        self.masks_dir = Path(masks_dir)
        self.in_channels = in_channels
        self.augment = augment
        self.target_size = target_size
        self.pairs: list[tuple[Path, Path]] = []
        for img_path in self.images:
            mask_path = self.masks_dir / img_path.name
            if not mask_path.exists():
                candidates = list(self.masks_dir.glob(f"{img_path.stem}.*"))
                if candidates:
                    mask_path = candidates[0]
            if mask_path.exists():
                self.pairs.append((img_path, mask_path))

    def __len__(self) -> int:
        return len(self.pairs)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor, str]:
        img_path, mask_path = self.pairs[idx]
        rgb = read_rgb(img_path)
        mask = read_binary_mask(mask_path)

        if self.target_size is not None:
            w, h = self.target_size
            rgb = cv2.resize(rgb, (w, h), interpolation=cv2.INTER_LINEAR)
            mask = cv2.resize(mask, (w, h), interpolation=cv2.INTER_NEAREST)

        if self.augment:
            rgb, mask = apply_rcaug(rgb, mask)

        x = build_multichannel_input(rgb, self.in_channels)
        y = mask.astype(np.float32)[None, ...]
        return torch.from_numpy(x), torch.from_numpy(y), img_path.name

def extract_instance_targets(instance_mask: np.ndarray) -> dict[str, torch.Tensor]:
    """Extract bounding boxes, binary masks, and labels from a native integer instance mask."""
    obj_ids = np.unique(instance_mask)
    obj_ids = obj_ids[obj_ids > 0]

    boxes: list[list[float]] = []
    masks: list[np.ndarray] = []

    for oid in obj_ids:
        bin_mask = (instance_mask == oid).astype(np.uint8)
        ys, xs = np.where(bin_mask > 0)
        if len(xs) == 0 or len(ys) == 0:
            continue
        x_min, x_max = float(xs.min()), float(xs.max() + 1)
        y_min, y_max = float(ys.min()), float(ys.max() + 1)
        if x_max <= x_min or y_max <= y_min:
            continue
        boxes.append([x_min, y_min, x_max, y_max])
        masks.append(bin_mask)

    if not boxes:
        h, w = instance_mask.shape
        return {
            "boxes": torch.zeros((0, 4), dtype=torch.float32),
            "labels": torch.zeros((0,), dtype=torch.int64),
            "masks": torch.zeros((0, h, w), dtype=torch.uint8),
        }

    return {
        "boxes": torch.tensor(boxes, dtype=torch.float32),
        "labels": torch.ones((len(boxes),), dtype=torch.int64),
        "masks": torch.tensor(np.stack(masks, axis=0), dtype=torch.uint8),
    }

class NucleiDataset(Dataset):
    """Dataset for Mask R-CNN reading native integer masks (0 = background, 1..K = nuclei)."""

    def __init__(
        self,
        images_dir: str | Path,
        masks_dir: str | Path,
        target_size: Optional[tuple[int, int]] = None,
    ) -> None:
        self.images = list_images(images_dir)
        self.masks_dir = Path(masks_dir)
        self.target_size = target_size
        self.pairs: list[tuple[Path, Path]] = []
        for img_path in self.images:
            mask_path = self.masks_dir / img_path.name
            if not mask_path.exists():
                candidates = list(self.masks_dir.glob(f"{img_path.stem}.*"))
                if candidates:
                    mask_path = candidates[0]
            if mask_path.exists():
                self.pairs.append((img_path, mask_path))

    def __len__(self) -> int:
        return len(self.pairs)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, dict[str, Any]]:
        img_path, mask_path = self.pairs[idx]
        rgb = read_rgb(img_path)
        inst_mask = read_instance_mask(mask_path)

        if self.target_size is not None:
            w, h = self.target_size
            rgb = cv2.resize(rgb, (w, h), interpolation=cv2.INTER_LINEAR)
            inst_mask = cv2.resize(inst_mask, (w, h), interpolation=cv2.INTER_NEAREST)

        img_t = torch.from_numpy(np.transpose(rgb.astype(np.float32) / 255.0, (2, 0, 1)))
        targets = extract_instance_targets(inst_mask)
        targets["image_name"] = img_path.name
        return img_t, targets

def collate_detection(batch: list[tuple[torch.Tensor, dict[str, Any]]]) -> tuple[list[torch.Tensor], list[dict[str, Any]]]:
    """Collate function for Mask R-CNN DataLoader."""
    images = [b[0] for b in batch]
    targets = [b[1] for b in batch]
    return images, targets
