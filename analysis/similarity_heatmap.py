"""
analysis/similarity_heatmap.py
-------------------------------
25×25 class cosine similarity heatmap.

For each model:
  1. Compute per-class embedding centroid (mean over all val samples of that class)
  2. L2-normalise centroids
  3. Build 25×25 cosine similarity matrix
  4. Plot annotated seaborn heatmap

Side-by-side SimCLR vs MAE comparison saved as high-res PNG.

Usage
-----
  python analysis/similarity_heatmap.py --config configs/eval.yaml \\
         --simclr_ckpt checkpoints/simclr/best.pt \\
         --mae_ckpt checkpoints/mae/best.pt
"""

import os
import sys
import argparse
from pathlib import Path
from typing import Optional, Dict

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
from omegaconf import OmegaConf
from tqdm import tqdm
import matplotlib.pyplot as plt
import seaborn as sns

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from data.utils import seed_everything
from data.rod_dataset import build_dataset, ROD_CLASSES
from data.augmentations import get_eval_transform


# ---------------------------------------------------------------------------
# Feature extraction
# ---------------------------------------------------------------------------

@torch.no_grad()
def extract_features(model, loader, device):
    model.eval()
    all_feats, all_labels = [], []
    for batch in tqdm(loader, desc="Extracting", leave=False):
        imgs = batch["image"].to(device, non_blocking=True)
        feats = model.encode(imgs)
        feats = F.normalize(feats, dim=-1)
        all_feats.append(feats.cpu().float().numpy())
        all_labels.append(batch["label"].numpy())
    return np.concatenate(all_feats, 0), np.concatenate(all_labels, 0)


def load_model(model_type: str, ckpt_path: str, device: torch.device):
    if model_type == "simclr":
        from models.simclr import build_simclr
        cfg = OmegaConf.load("configs/simclr.yaml")
        model = build_simclr(cfg).to(device)
    elif model_type == "mae":
        from models.mae import build_mae
        cfg = OmegaConf.load("configs/mae.yaml")
        model = build_mae(cfg).to(device)
    else:
        raise ValueError(model_type)
    ckpt = torch.load(ckpt_path, map_location=device)
    model.load_state_dict(ckpt["model"])
    model.eval()
    return model


# ---------------------------------------------------------------------------
# Centroid similarity matrix
# ---------------------------------------------------------------------------

def compute_class_similarity_matrix(
    feats: np.ndarray,
    labels: np.ndarray,
    n_classes: int = 25,
) -> np.ndarray:
    """
    Compute per-class centroids and return the cosine similarity matrix.

    Returns
    -------
    sim_matrix : (n_classes, n_classes) float32
    """
    centroids = np.zeros((n_classes, feats.shape[1]), dtype=np.float32)
    for cls_id in range(n_classes):
        mask = labels == cls_id
        if mask.sum() == 0:
            continue
        cls_feats = feats[mask]
        centroid = cls_feats.mean(axis=0)
        norm = np.linalg.norm(centroid)
        centroids[cls_id] = centroid / (norm + 1e-8)

    # Cosine similarity matrix: (n_classes, n_classes)
    sim_matrix = centroids @ centroids.T
    return sim_matrix


# ---------------------------------------------------------------------------
# Plot
# ---------------------------------------------------------------------------

def plot_similarity_heatmaps(
    matrices: Dict[str, np.ndarray],
    class_names: list,
    save_path: str,
) -> None:
    """
    Plot side-by-side similarity heatmaps for each model in `matrices`.

    Parameters
    ----------
    matrices   : dict mapping model_name → (n_classes, n_classes) similarity matrix
    class_names: list of 25 class name strings
    save_path  : output PNG path
    """
    n_models = len(matrices)
    fig, axes = plt.subplots(1, n_models, figsize=(12 * n_models, 11))
    if n_models == 1:
        axes = [axes]

    # Short class name labels (truncate long names for readability)
    short_names = [n[:12] for n in class_names]

    for ax, (model_name, sim_mat) in zip(axes, matrices.items()):
        mask = None  # show all cells
        sns.heatmap(
            sim_mat,
            ax=ax,
            xticklabels=short_names,
            yticklabels=short_names,
            vmin=-1.0,
            vmax=1.0,
            center=0.0,
            cmap="RdBu_r",
            annot=sim_mat.shape[0] <= 15,  # only annotate if small enough
            fmt=".2f",
            annot_kws={"size": 6},
            linewidths=0.3,
            linecolor="lightgray",
            cbar_kws={"shrink": 0.8},
        )
        ax.set_title(f"{model_name} — Class Cosine Similarity", fontsize=13, pad=12)
        ax.tick_params(axis="x", labelrotation=45, labelsize=7)
        ax.tick_params(axis="y", labelrotation=0, labelsize=7)

    plt.suptitle("Per-Class Embedding Centroid Similarity (Val Set)", fontsize=14, y=1.01)
    plt.tight_layout()
    fig.savefig(save_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved similarity heatmap → {save_path}")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main(
    cfg,
    simclr_ckpt: Optional[str] = None,
    mae_ckpt: Optional[str] = None,
) -> None:
    seed_everything(cfg.project.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    output_dir = os.path.join(cfg.project.output_dir, "figures")
    os.makedirs(output_dir, exist_ok=True)

    aug_cfg = OmegaConf.create({
        "crop_size": 224,
        "normalize_mean": [0.485, 0.456, 0.406],
        "normalize_std": [0.229, 0.224, 0.225],
    })
    transform = get_eval_transform(aug_cfg)
    val_ds = build_dataset(cfg, split="val", transform=transform)
    val_loader = DataLoader(val_ds, batch_size=256, num_workers=cfg.data.num_workers)

    matrices: Dict[str, np.ndarray] = {}

    for model_type, ckpt_path in [("SimCLR", simclr_ckpt), ("MAE", mae_ckpt)]:
        if ckpt_path is None:
            continue
        internal_type = model_type.lower()
        print(f"Processing {model_type}...")
        model = load_model(internal_type, ckpt_path, device)
        feats, labels = extract_features(model, val_loader, device)
        sim_mat = compute_class_similarity_matrix(feats, labels, n_classes=len(ROD_CLASSES))
        matrices[model_type] = sim_mat
        print(f"  Similarity matrix computed: {sim_mat.shape}")

    if not matrices:
        print("No checkpoints provided; exiting.")
        return

    save_path = os.path.join(output_dir, "class_similarity_heatmap.png")
    plot_similarity_heatmaps(matrices, ROD_CLASSES, save_path)

    # Save raw matrices as numpy
    for name, mat in matrices.items():
        np_path = os.path.join(output_dir, f"sim_matrix_{name.lower()}.npy")
        np.save(np_path, mat)

    try:
        import wandb
        if cfg.logging.wandb:
            wandb.init(project=cfg.project.name, name="similarity_heatmap", reinit=True)
            wandb.log({"similarity_heatmap": wandb.Image(save_path)})
            wandb.finish()
    except Exception:
        pass


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def parse_args():
    parser = argparse.ArgumentParser(description="Class similarity heatmap")
    parser.add_argument("--config", type=str, default="configs/eval.yaml")
    parser.add_argument("--simclr_ckpt", type=str, default=None)
    parser.add_argument("--mae_ckpt", type=str, default=None)
    parser.add_argument("overrides", nargs="*")
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    cfg = OmegaConf.load(args.config)
    if args.overrides:
        cfg = OmegaConf.merge(cfg, OmegaConf.from_dotlist(args.overrides))
    main(cfg, args.simclr_ckpt, args.mae_ckpt)
