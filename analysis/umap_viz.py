"""
analysis/umap_viz.py
--------------------
UMAP visualisation of learned representations.

Produces a side-by-side 4-panel plot:
  SimCLR (whole) | MAE (whole) | SimCLR (cropped) | MAE (cropped)

Each panel colours 5000 random samples by their ground-truth class label.
Saved as a high-resolution PNG (300 DPI).

Usage
-----
  python analysis/umap_viz.py --config configs/eval.yaml \\
         --simclr_ckpt checkpoints/simclr/best.pt \\
         --mae_ckpt checkpoints/mae/best.pt
"""

import os
import sys
import argparse
from pathlib import Path
from typing import Optional

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
from omegaconf import OmegaConf
from tqdm import tqdm
import matplotlib.pyplot as plt
import matplotlib.cm as cm

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from data.utils import seed_everything
from data.rod_dataset import WholeImageDataset, CroppedBoxDataset, ROD_CLASSES
from data.augmentations import get_eval_transform


# ---------------------------------------------------------------------------
# Feature extraction
# ---------------------------------------------------------------------------

@torch.no_grad()
def extract_features(model, loader, device, max_samples=5000):
    model.eval()
    all_feats, all_labels = [], []
    total = 0
    for batch in tqdm(loader, desc="UMAP feature extraction", leave=False):
        if total >= max_samples:
            break
        imgs = batch["image"].to(device, non_blocking=True)
        labels = batch["label"]
        feats = model.encode(imgs)
        feats = F.normalize(feats, dim=-1)
        all_feats.append(feats.cpu().float().numpy())
        all_labels.append(labels.numpy())
        total += imgs.shape[0]
    feats = np.concatenate(all_feats, 0)[:max_samples]
    labels = np.concatenate(all_labels, 0)[:max_samples]
    return feats, labels


def load_model(model_type: str, checkpoint_path: str, device: torch.device):
    """Load a pre-trained SSL model from a checkpoint."""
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
    ckpt = torch.load(checkpoint_path, map_location=device)
    model.load_state_dict(ckpt["model"])
    model.eval()
    return model


def build_loader(
    cfg,
    split: str,
    mode: str,
    transform,
    batch_size: int = 256,
):
    """Build a DataLoader for whole or cropped dataset."""
    data_root = cfg.data.root
    yaml_path = cfg.data.yaml_path
    if mode == "whole":
        ds = WholeImageDataset(data_root, yaml_path, split=split, transform=transform)
    else:
        ds = CroppedBoxDataset(data_root, yaml_path, split=split, transform=transform,
                               box_padding=cfg.data.box_padding)
    return DataLoader(ds, batch_size=batch_size, shuffle=True,
                      num_workers=cfg.data.num_workers, drop_last=False)


# ---------------------------------------------------------------------------
# UMAP projection
# ---------------------------------------------------------------------------

def compute_umap(feats: np.ndarray, seed: int = 42) -> np.ndarray:
    try:
        import umap
    except ImportError:
        raise ImportError("umap-learn required: pip install umap-learn")
    reducer = umap.UMAP(n_neighbors=15, min_dist=0.1, random_state=seed)
    return reducer.fit_transform(feats)


# ---------------------------------------------------------------------------
# Plotting
# ---------------------------------------------------------------------------

def plot_umap(
    embeddings_list,   # list of (embedding_2d, labels, title)
    save_path: str,
    n_classes: int = 25,
):
    """Plot up to 4 UMAP panels side by side."""
    n_panels = len(embeddings_list)
    fig, axes = plt.subplots(1, n_panels, figsize=(7 * n_panels, 7))
    if n_panels == 1:
        axes = [axes]

    cmap = cm.get_cmap("tab20", n_classes)
    # Extend with a second colormap for 25 classes
    colors = [cmap(i % 20) for i in range(n_classes)]

    for ax, (emb, labels, title) in zip(axes, embeddings_list):
        valid = labels != -1
        emb_v = emb[valid]
        lbl_v = labels[valid]

        for cls_id in range(n_classes):
            mask = lbl_v == cls_id
            if mask.sum() == 0:
                continue
            ax.scatter(
                emb_v[mask, 0], emb_v[mask, 1],
                c=[colors[cls_id]],
                label=ROD_CLASSES[cls_id],
                s=4, alpha=0.6, linewidths=0,
            )
        ax.set_title(title, fontsize=12)
        ax.axis("off")

    # Add legend to last panel only
    handles, labels_legend = axes[-1].get_legend_handles_labels()
    fig.legend(
        handles, labels_legend,
        loc="lower center",
        ncol=5,
        fontsize=7,
        markerscale=3,
        bbox_to_anchor=(0.5, -0.05),
    )
    plt.suptitle("UMAP Projections of SSL Representations", fontsize=14, y=1.02)
    plt.tight_layout()
    fig.savefig(save_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved UMAP plot → {save_path}")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main(
    cfg,
    simclr_ckpt: Optional[str] = None,
    mae_ckpt: Optional[str] = None,
    n_samples: int = 5000,
    split: str = "val",
) -> None:
    seed_everything(cfg.project.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    output_dir = os.path.join(cfg.project.output_dir, "figures")
    os.makedirs(output_dir, exist_ok=True)

    aug_cfg = OmegaConf.create({"crop_size": 224, "normalize_mean": [0.485, 0.456, 0.406],
                                 "normalize_std": [0.229, 0.224, 0.225]})
    transform = get_eval_transform(aug_cfg)

    panels = []

    for model_type, ckpt_path in [("simclr", simclr_ckpt), ("mae", mae_ckpt)]:
        if ckpt_path is None:
            continue
        model = load_model(model_type, ckpt_path, device)

        for mode in ["whole", "cropped"]:
            print(f"Extracting {model_type} ({mode}) features for UMAP...")
            loader = build_loader(cfg, split, mode, transform)
            feats, labels = extract_features(model, loader, device, max_samples=n_samples)
            print(f"  {feats.shape} features collected")
            print(f"  Running UMAP...")
            emb_2d = compute_umap(feats, seed=cfg.project.seed)
            title = f"{model_type.upper()} ({'Whole' if mode == 'whole' else 'Cropped'})"
            panels.append((emb_2d, labels, title))

    if not panels:
        print("No checkpoints provided; exiting.")
        return

    save_path = os.path.join(output_dir, "umap_comparison.png")
    plot_umap(panels, save_path, n_classes=len(ROD_CLASSES))

    try:
        import wandb
        if cfg.logging.wandb:
            import wandb
            wandb.init(project=cfg.project.name, name="umap_visualization", reinit=True)
            wandb.log({"umap": wandb.Image(save_path)})
            wandb.finish()
    except Exception:
        pass


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def parse_args():
    parser = argparse.ArgumentParser(description="UMAP visualization")
    parser.add_argument("--config", type=str, default="configs/eval.yaml")
    parser.add_argument("--simclr_ckpt", type=str, default=None)
    parser.add_argument("--mae_ckpt", type=str, default=None)
    parser.add_argument("--n_samples", type=int, default=5000)
    parser.add_argument("--split", type=str, default="val")
    parser.add_argument("overrides", nargs="*")
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    cfg = OmegaConf.load(args.config)
    if args.overrides:
        cfg = OmegaConf.merge(cfg, OmegaConf.from_dotlist(args.overrides))
    main(cfg, args.simclr_ckpt, args.mae_ckpt, args.n_samples, args.split)
