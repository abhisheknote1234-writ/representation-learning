"""
data/utils.py
-------------
Utility functions shared across the pipeline:
  - YOLO bounding-box annotation parser
  - Patch-index converter (pixel box → ViT patch indices)
  - Global reproducibility seeding
  - data.yaml loader
"""

import os
import random
from pathlib import Path
from typing import List, Tuple, Dict, Optional

import numpy as np
import torch
import yaml


# ---------------------------------------------------------------------------
# Reproducibility
# ---------------------------------------------------------------------------

def seed_everything(seed: int) -> None:
    """Seed Python, NumPy, and PyTorch for full reproducibility."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    os.environ["PYTHONHASHSEED"] = str(seed)


# ---------------------------------------------------------------------------
# data.yaml loader
# ---------------------------------------------------------------------------

def load_data_yaml(yaml_path: str) -> Dict:
    """
    Load the YOLO data.yaml file and return a dict with:
      - 'names': list of class name strings
      - 'nc': number of classes (int)
      - 'train', 'val', 'test': relative or absolute split paths
    """
    with open(yaml_path, "r") as f:
        cfg = yaml.safe_load(f)
    assert "names" in cfg, "data.yaml must contain a 'names' key"
    return cfg


# ---------------------------------------------------------------------------
# YOLO annotation parser
# ---------------------------------------------------------------------------

def parse_yolo_annotation(
    label_path: str,
    img_w: int,
    img_h: int,
) -> List[Tuple[int, float, float, float, float]]:
    """
    Parse a single YOLO-format label file.

    YOLO format per line:
        class_id  cx  cy  w  h   (all coordinates normalised 0-1)

    Returns
    -------
    List of (class_id, x1, y1, x2, y2) in absolute pixel coordinates.
    Returns an empty list if the file doesn't exist or is empty.
    """
    boxes: List[Tuple[int, float, float, float, float]] = []
    if not os.path.exists(label_path):
        return boxes

    with open(label_path, "r") as f:
        for line in f:
            parts = line.strip().split()
            if len(parts) < 5:
                continue
            cls_id = int(parts[0])
            cx, cy, bw, bh = float(parts[1]), float(parts[2]), float(parts[3]), float(parts[4])
            # Convert normalised cx/cy/w/h → absolute pixel x1,y1,x2,y2
            x1 = (cx - bw / 2) * img_w
            y1 = (cy - bh / 2) * img_h
            x2 = (cx + bw / 2) * img_w
            y2 = (cy + bh / 2) * img_h
            boxes.append((cls_id, x1, y1, x2, y2))
    return boxes


def clamp_box(
    x1: float,
    y1: float,
    x2: float,
    y2: float,
    img_w: int,
    img_h: int,
) -> Tuple[int, int, int, int]:
    """Clamp absolute pixel coordinates to image boundaries."""
    x1 = max(0, int(round(x1)))
    y1 = max(0, int(round(y1)))
    x2 = min(img_w, int(round(x2)))
    y2 = min(img_h, int(round(y2)))
    return x1, y1, x2, y2


def add_padding_to_box(
    x1: float,
    y1: float,
    x2: float,
    y2: float,
    img_w: int,
    img_h: int,
    padding: float = 0.10,
) -> Tuple[int, int, int, int]:
    """
    Add proportional padding around a bounding box (10% of box side by default).

    Parameters
    ----------
    x1, y1, x2, y2 : absolute pixel coordinates
    img_w, img_h   : image dimensions (for clamping)
    padding        : fraction of box width/height to add on each side
    """
    box_w = x2 - x1
    box_h = y2 - y1
    pad_x = box_w * padding
    pad_y = box_h * padding
    x1_padded = x1 - pad_x
    y1_padded = y1 - pad_y
    x2_padded = x2 + pad_x
    y2_padded = y2 + pad_y
    return clamp_box(x1_padded, y1_padded, x2_padded, y2_padded, img_w, img_h)


# ---------------------------------------------------------------------------
# Patch index converter (pixel box → ViT patch indices)
# ---------------------------------------------------------------------------

def box_to_patch_indices(
    x1: float,
    y1: float,
    x2: float,
    y2: float,
    img_size: int,
    patch_size: int,
) -> List[int]:
    """
    Convert an absolute-pixel bounding box to a list of ViT patch linear indices.

    The ViT image grid has (img_size // patch_size) patches per side.
    Patch (row, col) maps to linear index: row * num_patches_per_side + col.

    Parameters
    ----------
    x1, y1, x2, y2 : absolute pixel coordinates of the box
    img_size        : square input size (e.g. 224)
    patch_size      : ViT patch size (e.g. 16)

    Returns
    -------
    List of integer patch indices that overlap the box.
    """
    n = img_size // patch_size  # patches per side (14 for 224/16)
    scale = n / img_size

    # Convert pixel coords to patch-grid coords
    col_min = max(0, int(x1 * scale))
    row_min = max(0, int(y1 * scale))
    col_max = min(n - 1, int((x2 - 1) * scale))
    row_max = min(n - 1, int((y2 - 1) * scale))

    indices: List[int] = []
    for r in range(row_min, row_max + 1):
        for c in range(col_min, col_max + 1):
            indices.append(r * n + c)
    return indices


def yolo_norm_to_patch_indices(
    cx: float,
    cy: float,
    bw: float,
    bh: float,
    img_size: int,
    patch_size: int,
) -> List[int]:
    """
    Convenience wrapper: convert normalised YOLO box to patch indices.

    Parameters
    ----------
    cx, cy, bw, bh : normalised YOLO box coordinates (0-1)
    img_size        : input image size (e.g. 224)
    patch_size      : ViT patch size (e.g. 16)
    """
    x1 = (cx - bw / 2) * img_size
    y1 = (cy - bh / 2) * img_size
    x2 = (cx + bw / 2) * img_size
    y2 = (cy + bh / 2) * img_size
    return box_to_patch_indices(x1, y1, x2, y2, img_size, patch_size)


# ---------------------------------------------------------------------------
# Label file path resolver
# ---------------------------------------------------------------------------

def img_path_to_label_path(img_path: str) -> str:
    """
    Resolve the YOLO label .txt path from an image path.

    Assumes standard YOLO directory layout:
        .../images/train/foo.jpg  →  .../labels/train/foo.txt
    """
    p = Path(img_path)
    # Replace 'images' directory component with 'labels'
    parts = list(p.parts)
    try:
        img_idx = len(parts) - 1 - parts[::-1].index("images")
        parts[img_idx] = "labels"
    except ValueError:
        # Fallback: just replace in string
        pass
    label_path = Path(*parts).with_suffix(".txt")
    return str(label_path)


# ---------------------------------------------------------------------------
# Misc helpers
# ---------------------------------------------------------------------------

def count_classes(
    split_img_paths: List[str],
    num_classes: int,
) -> np.ndarray:
    """
    Count number of bounding-box annotations per class across a split.

    Returns
    -------
    np.ndarray of shape (num_classes,) with per-class counts.
    """
    counts = np.zeros(num_classes, dtype=np.int64)
    for img_path in split_img_paths:
        label_path = img_path_to_label_path(img_path)
        if not os.path.exists(label_path):
            continue
        with open(label_path, "r") as f:
            for line in f:
                parts = line.strip().split()
                if len(parts) >= 1:
                    cls_id = int(parts[0])
                    if 0 <= cls_id < num_classes:
                        counts[cls_id] += 1
    return counts
