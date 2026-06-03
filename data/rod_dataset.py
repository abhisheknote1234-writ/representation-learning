"""
data/rod_dataset.py
-------------------
Two dataset modes for the ROD (Real-Time Obstacle Detection) dataset:

  WholeImageDataset  : returns the full image (ignores bounding boxes).
                       Used for SSL pre-training.

  CroppedBoxDataset  : returns one cropped region per annotated bounding box.
                       Used for object-centric embedding evaluation.

Both support:
  - Arbitrary transforms (SimCLR pair, MAE single view, eval)
  - Lazy annotation loading
  - An optional label_fraction argument for semi-supervised experiments
"""

import os
import random
from pathlib import Path
from typing import Callable, List, Optional, Tuple, Dict, Any

import numpy as np
from PIL import Image
import torch
from torch.utils.data import Dataset

from data.utils import (
    load_data_yaml,
    parse_yolo_annotation,
    add_padding_to_box,
    img_path_to_label_path,
)


# ---------------------------------------------------------------------------
# Shared helpers
# ---------------------------------------------------------------------------

ROD_CLASSES: List[str] = [
    "Bike", "Building", "Car", "Person", "Stairs", "Traffic Sign",
    "Electrical Pole", "Road", "Motorcycle", "Dustbin", "Dog",
    "Manhole", "Tree", "Guard Rail", "Pedestrian Crosswalk",
    "Truck", "Bus", "Bench", "Traffic Cone", "Fire Hydrant",
    "Traffic Barrel", "Plant Pot", "Electrical Box", "Chair",
    "Bicycle Rack"
]

NUM_CLASSES: int = 25


def _collect_image_paths(split_root: str) -> List[str]:
    """
    Collect all image paths under a split directory.

    Accepts common image extensions.
    """
    exts = {".jpg", ".jpeg", ".png", ".bmp", ".tiff", ".webp"}
    paths: List[str] = []
    for entry in sorted(Path(split_root).rglob("*")):
        if entry.suffix.lower() in exts:
            paths.append(str(entry))
    return paths


def _resolve_split_root(data_root: str, yaml_cfg: Dict, split: str) -> str:
    """
    Resolve the absolute directory for a split ('train'/'val'/'test').

    data.yaml may store relative or absolute paths.
    """
    raw = yaml_cfg.get(split, split)   # fallback to split name itself
    if os.path.isabs(raw):
        return raw
    return os.path.join(data_root, raw)


def _subsample_indices(
    indices: List[int],
    labels: List[int],
    fraction: float,
    seed: int = 42,
) -> List[int]:
    """
    Stratified sub-sampling to keep `fraction` of labels.

    Ensures at least one sample per class when possible.
    Excludes label=-1 (unannotated) from the sub-sampling process.
    """
    if fraction >= 1.0:
        return indices

    rng = random.Random(seed)
    # Group indices by class (ignoring -1)
    class_to_indices: Dict[int, List[int]] = {}
    for idx, lbl in zip(indices, labels):
        if lbl != -1:
            class_to_indices.setdefault(lbl, []).append(idx)

    sampled: List[int] = []
    for cls, cls_indices in class_to_indices.items():
        n_keep = max(1, int(len(cls_indices) * fraction))
        sampled.extend(rng.sample(cls_indices, n_keep))
    return sampled


# ---------------------------------------------------------------------------
# WholeImageDataset
# ---------------------------------------------------------------------------

class WholeImageDataset(Dataset):
    """
    Returns the full image, optionally transformed.

    The class label assigned to an image is that of its first annotated box
    (or -1 if unannotated). This is used only for evaluation, not training.

    Parameters
    ----------
    data_root    : path to dataset root (parent of images/ and labels/)
    yaml_path    : path to data.yaml
    split        : 'train' | 'val' | 'test'
    transform    : callable applied to the PIL image
    label_fraction : keep only this fraction of the dataset (stratified)
    seed         : random seed for sub-sampling
    """

    def __init__(
        self,
        data_root: str,
        yaml_path: str,
        split: str = "train",
        transform: Optional[Callable] = None,
        label_fraction: float = 1.0,
        seed: int = 42,
    ) -> None:
        super().__init__()
        self.transform = transform
        self.data_root = data_root

        yaml_cfg = load_data_yaml(yaml_path)
        self.class_names: List[str] = yaml_cfg.get("names", ROD_CLASSES)

        split_root = _resolve_split_root(data_root, yaml_cfg, split)
        self.img_paths: List[str] = _collect_image_paths(split_root)

        if not self.img_paths:
            raise FileNotFoundError(
                f"No images found in split '{split}' under: {split_root}"
            )

        # Build lightweight label list (first box class per image, or -1)
        self.labels: List[int] = self._build_labels()

        # Optional stratified sub-sampling for semi-supervised experiments
        all_indices = list(range(len(self.img_paths)))
        sampled = _subsample_indices(all_indices, self.labels, label_fraction, seed)
        self.img_paths = [self.img_paths[i] for i in sampled]
        self.labels = [self.labels[i] for i in sampled]

    def _build_labels(self) -> List[int]:
        """Assign the class of the first box per image (or -1)."""
        labels: List[int] = []
        for img_path in self.img_paths:
            label_path = img_path_to_label_path(img_path)
            if not os.path.exists(label_path):
                labels.append(-1)
                continue
            with open(label_path, "r") as f:
                first_line = f.readline().strip()
            if first_line:
                cls_id = int(first_line.split()[0])
                labels.append(cls_id)
            else:
                labels.append(-1)
        return labels

    def __len__(self) -> int:
        return len(self.img_paths)

    def __getitem__(self, idx: int) -> Dict[str, Any]:
        img_path = self.img_paths[idx]
        img = Image.open(img_path).convert("RGB")
        label = self.labels[idx]

        if self.transform is not None:
            img = self.transform(img)

        return {
            "image": img,
            "label": label,
            "img_path": img_path,
        }


# ---------------------------------------------------------------------------
# CroppedBoxDataset
# ---------------------------------------------------------------------------

class CroppedBoxDataset(Dataset):
    """
    Returns individual cropped bounding-box regions with padding.

    Each item is one annotated box, not one image. This dataset is used
    for object-centric embedding evaluation.

    Parameters
    ----------
    data_root    : path to dataset root
    yaml_path    : path to data.yaml
    split        : 'train' | 'val' | 'test'
    transform    : callable applied to the cropped PIL image
    box_padding  : fractional padding added to each side (default 0.10 = 10%)
    min_box_size : discard crops smaller than this many pixels on any side
    label_fraction : stratified sub-sampling fraction
    seed         : random seed
    """

    def __init__(
        self,
        data_root: str,
        yaml_path: str,
        split: str = "train",
        transform: Optional[Callable] = None,
        box_padding: float = 0.10,
        min_box_size: int = 16,
        label_fraction: float = 1.0,
        seed: int = 42,
    ) -> None:
        super().__init__()
        self.transform = transform
        self.box_padding = box_padding
        self.min_box_size = min_box_size

        yaml_cfg = load_data_yaml(yaml_path)
        self.class_names: List[str] = yaml_cfg.get("names", ROD_CLASSES)

        split_root = _resolve_split_root(data_root, yaml_cfg, split)
        img_paths: List[str] = _collect_image_paths(split_root)

        # Build flat list of (img_path, box, class_id) entries
        self.items: List[Tuple[str, Tuple[int, int, int, int], int]] = []
        self._build_items(img_paths)

        # Stratified sub-sampling
        if label_fraction < 1.0:
            all_indices = list(range(len(self.items)))
            all_labels = [self.items[i][2] for i in all_indices]
            sampled = _subsample_indices(all_indices, all_labels, label_fraction, seed)
            self.items = [self.items[i] for i in sampled]

    def _build_items(self, img_paths: List[str]) -> None:
        """Iterate all images and accumulate valid (image, box, class) triples."""
        for img_path in img_paths:
            label_path = img_path_to_label_path(img_path)
            if not os.path.exists(label_path):
                continue

            # Read image size without loading pixel data (fast)
            try:
                with Image.open(img_path) as probe:
                    w, h = probe.size
            except Exception:
                continue

            boxes = parse_yolo_annotation(label_path, w, h)
            for cls_id, x1, y1, x2, y2 in boxes:
                px1, py1, px2, py2 = add_padding_to_box(
                    x1, y1, x2, y2, w, h, self.box_padding
                )
                # Discard degenerate crops
                if (px2 - px1) < self.min_box_size or (py2 - py1) < self.min_box_size:
                    continue
                self.items.append((img_path, (px1, py1, px2, py2), cls_id))

    def __len__(self) -> int:
        return len(self.items)

    def __getitem__(self, idx: int) -> Dict[str, Any]:
        img_path, (x1, y1, x2, y2), cls_id = self.items[idx]
        img = Image.open(img_path).convert("RGB")
        crop = img.crop((x1, y1, x2, y2))

        if self.transform is not None:
            crop = self.transform(crop)

        return {
            "image": crop,
            "label": cls_id,
            "img_path": img_path,
            "box": (x1, y1, x2, y2),
        }


# ---------------------------------------------------------------------------
# Factory function
# ---------------------------------------------------------------------------

def build_dataset(
    cfg,
    split: str,
    transform: Optional[Callable] = None,
    label_fraction: float = 1.0,
) -> Dataset:
    """
    Convenience factory: build WholeImageDataset or CroppedBoxDataset
    based on cfg.data.dataset_mode.

    Parameters
    ----------
    cfg           : OmegaConf config (must have cfg.data)
    split         : 'train' | 'val' | 'test'
    transform     : image transform callable
    label_fraction: fraction of labels to use (stratified)
    """
    mode = cfg.data.dataset_mode
    data_root = cfg.data.root
    yaml_path = cfg.data.yaml_path

    if mode == "whole":
        return WholeImageDataset(
            data_root=data_root,
            yaml_path=yaml_path,
            split=split,
            transform=transform,
            label_fraction=label_fraction,
            seed=cfg.project.seed,
        )
    elif mode == "cropped":
        return CroppedBoxDataset(
            data_root=data_root,
            yaml_path=yaml_path,
            split=split,
            transform=transform,
            box_padding=cfg.data.box_padding,
            label_fraction=label_fraction,
            seed=cfg.project.seed,
        )
    else:
        raise ValueError(
            f"Unknown dataset_mode='{mode}'. Choose 'whole' or 'cropped'."
        )
