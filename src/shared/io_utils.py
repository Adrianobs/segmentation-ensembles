"""I/O utilities, reproducibility, checkpoint resolution, and path management."""

from __future__ import annotations

import gc
import json
import os
import random
from pathlib import Path
from typing import Any, Optional

import numpy as np
import pandas as pd
import torch

IMAGE_EXTENSIONS = (".png", ".jpg", ".jpeg", ".tif", ".tiff", ".bmp")

def set_seed(seed: int = 42) -> None:
    """Set random seeds for Python, NumPy, and PyTorch."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)

def cleanup_gpu() -> None:
    """Free unused Python objects and CUDA cache."""
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

def get_hf_token() -> Optional[str]:
    """Read HuggingFace token strictly from environment variable."""
    return os.environ.get("HF_TOKEN")

def ensure_dir(path: str | Path) -> Path:
    """Create directory if it does not exist and return Path."""
    p = Path(path)
    p.mkdir(parents=True, exist_ok=True)
    return p

def list_images(directory: str | Path) -> list[Path]:
    """List sorted image files in a directory."""
    d = Path(directory)
    if not d.exists():
        return []
    return sorted(
        p for p in d.iterdir()
        if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS
    )

def atomic_write_csv(df: pd.DataFrame, path: str | Path, index: bool = False) -> Path:
    """Write a DataFrame to CSV atomically via a temporary file."""
    target = Path(path)
    ensure_dir(target.parent)
    tmp = target.with_suffix(target.suffix + ".tmp")
    df.to_csv(tmp, index=index)
    tmp.replace(target)
    return target

def read_json(path: str | Path) -> dict[str, Any]:
    """Read JSON file into a dictionary."""
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)

def write_json(data: dict[str, Any], path: str | Path) -> Path:
    """Write dictionary to JSON atomically."""
    target = Path(path)
    ensure_dir(target.parent)
    tmp = target.with_suffix(target.suffix + ".tmp")
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2, ensure_ascii=False)
    tmp.replace(target)
    return target

def save_checkpoint(state: dict[str, Any], path: str | Path) -> Path:
    """Save PyTorch checkpoint safely."""
    target = Path(path)
    ensure_dir(target.parent)
    tmp = target.with_suffix(target.suffix + ".tmp")
    torch.save(state, tmp)
    tmp.replace(target)
    return target

def load_checkpoint(path: str | Path, map_location: str | torch.device = "cpu") -> dict[str, Any]:
    """Load PyTorch checkpoint safely."""
    return torch.load(path, map_location=map_location, weights_only=False)

def resolve_checkpoint(candidates: list[str | Path]) -> Optional[Path]:
    """Return the first existing checkpoint path from candidates."""
    for c in candidates:
        p = Path(c)
        if p.is_file():
            return p
    return None

def resolve_split_dirs(dataset_dir: str | Path, split: str) -> tuple[Path, Path]:
    """Resolve (images_dir, masks_dir) supporting both 'images' and legacy 'imgs'."""
    base = Path(dataset_dir) / split
    img_dir = base / "images"
    if not img_dir.exists() and (base / "imgs").exists():
        img_dir = base / "imgs"
    return img_dir, base / "masks"
