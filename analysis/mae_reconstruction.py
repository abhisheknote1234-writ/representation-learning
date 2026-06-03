"""
analysis/mae_reconstruction.py
-------------------------------
MAE reconstruction visualisation: 25-row grid (one per obstacle class).

Each row: [Masked Input | Reconstruction | Original]
Saved as a single tall PNG.

Usage
-----
  python analysis/mae_reconstruction.py --config configs/eval.yaml \\
         --checkpoint checkpoints/mae/best.pt
"""

import os
import sys
import argparse
from pathlib import Path
from typing import List, Optional, Tuple

import numpy as np
import torch
from torch.utils.data import DataLoader
from omegaconf import OmegaConf
from PIL import Image
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from data.utils import seed_everything
from data.rod_dataset import build_dataset, ROD_CLASSES
from data.augmentations import get_eval_transform


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def unnormalize(
    tensor: torch.Tensor,
    mean: Tuple[float, ...] = (0.485, 0.456, 0.406),
    std: Tuple[float, ...] = (0.229, 0.224, 0.225),
) -> np.ndarray:
    """
    Unnormalise a (C, H, W) tensor to a (H, W, 3) uint8 numpy array.
    """
    m = torch.tensor(mean, device=tensor.device).view(3, 1, 1)
    s = torch.tensor(std, device=tensor.device).view(3, 1, 1)
    img = (tensor * s + m).clamp(0, 1)
    return (img.permute(1, 2, 0).cpu().float().numpy() * 255).astype(np.uint8)


def select_one_per_class(
    dataset,
    n_classes: int = 25,
    seed: int = 42,
) -> List[int]:
    """
    Select one dataset index per class (the first one found in shuffled order).
    """
    rng = np.random.RandomState(seed)
    all_indices = np.arange(len(dataset))
    rng.shuffle(all_indices)

    selected: dict = {}
    for idx in all_indices:
        if len(selected) == n_classes:
            break
        label = dataset.labels[idx] if hasattr(dataset, "labels") else dataset[idx]["label"]
        if isinstance(label, torch.Tensor):
            label = label.item()
        if label not in selected and 0 <= label < n_classes:
            selected[label] = int(idx)

    # Return in class order (0..24), skipping any missing
    return [selected[c] for c in range(n_classes) if c in selected]


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main(cfg, checkpoint_path: str) -> None:
    seed_everything(cfg.project.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    output_dir = os.path.join(cfg.project.output_dir, "figures")
    os.makedirs(output_dir, exist_ok=True)

    # ── Load MAE model ────────────────────────────────────────────────────
    from models.mae import build_mae
    mae_cfg = OmegaConf.load("configs/mae.yaml")
    model = build_mae(mae_cfg).to(device)
    ckpt = torch.load(checkpoint_path, map_location=device)
    model.load_state_dict(ckpt["model"])
    model.eval()

    # ── Dataset ───────────────────────────────────────────────────────────
    aug_cfg = OmegaConf.create({
        "crop_size": 224,
        "normalize_mean": [0.485, 0.456, 0.406],
        "normalize_std": [0.229, 0.224, 0.225],
    })
    transform = get_eval_transform(aug_cfg)
    val_ds = build_dataset(cfg, split="val", transform=transform)

    # Select one image per class
    selected_indices = select_one_per_class(val_ds, n_classes=len(ROD_CLASSES),
                                            seed=cfg.project.seed)
    print(f"Selected {len(selected_indices)} images (one per class)")

    # ── Generate reconstructions ─────────────────────────────────────────
    rows: List[Tuple[np.ndarray, np.ndarray, np.ndarray, str]] = []

    for idx in tqdm(selected_indices, desc="Generating reconstructions"):
        item = val_ds[idx]
        img_tensor = item["image"].unsqueeze(0).to(device)  # (1, 3, H, W)
        label = item["label"]
        cls_name = ROD_CLASSES[label] if 0 <= label < len(ROD_CLASSES) else "Unknown"

        with torch.no_grad():
            masked_in, recon_out, original = model.get_reconstruction_grid(img_tensor)

        masked_np = unnormalize(masked_in[0])
        recon_np = unnormalize(recon_out[0])
        orig_np = unnormalize(original[0])
        rows.append((masked_np, recon_np, orig_np, cls_name))

    # ── Plot 25-row grid ─────────────────────────────────────────────────
    n_rows = len(rows)
    n_cols = 3
    fig = plt.figure(figsize=(n_cols * 3.2, n_rows * 3.2))
    gs = gridspec.GridSpec(n_rows, n_cols, figure=fig, hspace=0.05, wspace=0.02)

    col_titles = ["Masked Input", "Reconstruction", "Original"]
    for col, ctitle in enumerate(col_titles):
        fig.text(
            (col + 0.5) / n_cols, 1.002,
            ctitle, ha="center", va="bottom",
            fontsize=12, fontweight="bold",
        )

    for row_idx, (masked, recon, orig, cls_name) in enumerate(rows):
        for col_idx, (img, title) in enumerate(
            zip([masked, recon, orig], col_titles)
        ):
            ax = fig.add_subplot(gs[row_idx, col_idx])
            ax.imshow(img)
            ax.axis("off")
            if col_idx == 0:
                ax.set_ylabel(cls_name, fontsize=8, rotation=0,
                              labelpad=60, va="center")

    plt.suptitle("MAE Reconstruction — One Per Obstacle Class", fontsize=14, y=1.005)

    save_path = os.path.join(output_dir, "mae_reconstruction_grid.png")
    fig.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved reconstruction grid → {save_path}")

    try:
        import wandb
        if cfg.logging.wandb:
            wandb.init(project=cfg.project.name, name="mae_reconstruction_grid", reinit=True)
            wandb.log({"mae_reconstruction": wandb.Image(save_path)})
            wandb.finish()
    except Exception:
        pass


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def parse_args():
    parser = argparse.ArgumentParser(description="MAE reconstruction grid")
    parser.add_argument("--config", type=str, default="configs/eval.yaml")
    parser.add_argument("--checkpoint", type=str, required=True)
    parser.add_argument("overrides", nargs="*")
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    cfg = OmegaConf.load(args.config)
    if args.overrides:
        cfg = OmegaConf.merge(cfg, OmegaConf.from_dotlist(args.overrides))
    main(cfg, args.checkpoint)
