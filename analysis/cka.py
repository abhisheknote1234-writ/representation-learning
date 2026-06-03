"""
analysis/cka.py
---------------
Centred Kernel Alignment (CKA) between SimCLR layer outputs and MAE encoder layers.

CKA measures representational similarity between neural network layers.
CKA = 1 means identical representations; CKA = 0 means orthogonal.

Reference: Kornblith et al., "Similarity of Neural Network Representations
           Revisited", ICML 2019.

Produces a heatmap: SimCLR ResNet stages (rows) × MAE ViT blocks (columns).

Usage
-----
  python analysis/cka.py --config configs/eval.yaml \\
         --simclr_ckpt checkpoints/simclr/best.pt \\
         --mae_ckpt checkpoints/mae/best.pt
"""

import os
import sys
import argparse
from pathlib import Path
from typing import Dict, List

import numpy as np
import torch
from torch.utils.data import DataLoader
from omegaconf import OmegaConf
from tqdm import tqdm
import matplotlib.pyplot as plt
import seaborn as sns

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from data.utils import seed_everything
from data.rod_dataset import build_dataset
from data.augmentations import get_eval_transform


# ---------------------------------------------------------------------------
# CKA implementation (linear kernel)
# ---------------------------------------------------------------------------

def gram_matrix(X: np.ndarray) -> np.ndarray:
    """Compute the linear kernel (Gram) matrix: K = X @ X^T."""
    return X @ X.T


def centre_gram(K: np.ndarray) -> np.ndarray:
    """Double-centre the Gram matrix."""
    n = K.shape[0]
    H = np.eye(n) - np.ones((n, n)) / n
    return H @ K @ H


def linear_cka(X: np.ndarray, Y: np.ndarray) -> float:
    """
    Linear CKA between representation matrices X and Y.

    Parameters
    ----------
    X : (N, D_x) — representations from model A
    Y : (N, D_y) — representations from model B

    Returns
    -------
    cka : float in [0, 1]
    """
    # Subsample to at most 2048 to keep memory manageable
    n = min(X.shape[0], 2048)
    rng = np.random.RandomState(42)
    idx = rng.choice(X.shape[0], n, replace=False)
    X = X[idx]
    Y = Y[idx]

    # Centre
    X = X - X.mean(axis=0, keepdims=True)
    Y = Y - Y.mean(axis=0, keepdims=True)

    K = gram_matrix(X)
    L = gram_matrix(Y)
    Kc = centre_gram(K)
    Lc = centre_gram(L)

    hsic_xy = (Kc * Lc).sum()
    hsic_xx = np.sqrt((Kc * Kc).sum())
    hsic_yy = np.sqrt((Lc * Lc).sum())

    denom = hsic_xx * hsic_yy
    if denom < 1e-12:
        return 0.0
    return float(hsic_xy / denom)


# ---------------------------------------------------------------------------
# Feature extraction with hooks
# ---------------------------------------------------------------------------

@torch.no_grad()
def extract_simclr_layer_features(
    model,
    loader: DataLoader,
    device: torch.device,
    max_samples: int = 2048,
) -> Dict[str, np.ndarray]:
    """
    Extract intermediate activations from a SimCLR ResNet-50.

    Uses the 4 main ResNet layer blocks as probe points.
    Returns dict: layer_name → (N, D) array.
    """
    model.eval()

    # ResNet backbone layers
    encoder = model.backbone.encoder  # nn.Sequential of ResNet modules
    layer_names = ["layer1", "layer2", "layer3", "layer4"]
    activations: Dict[str, List] = {n: [] for n in layer_names}
    handles = []

    # Identify ResNet layer modules by position in the Sequential
    # ResNet50: children = conv1, bn1, relu, maxpool, layer1, layer2, layer3, layer4, avgpool
    resnet_children = list(model.backbone.encoder.children())
    # layer1..4 are at indices 4,5,6,7
    layer_map = {
        "layer1": resnet_children[4],
        "layer2": resnet_children[5],
        "layer3": resnet_children[6],
        "layer4": resnet_children[7],
    }

    def make_hook(name):
        def hook(module, inp, out):
            # out: (B, C, H, W) — global average pool → (B, C)
            pooled = out.mean(dim=[2, 3]) if out.dim() == 4 else out
            activations[name].append(pooled.detach().cpu().float())
        return hook

    for name, layer in layer_map.items():
        h = layer.register_forward_hook(make_hook(name))
        handles.append(h)

    total = 0
    for batch in tqdm(loader, desc="SimCLR layer extraction", leave=False):
        if total >= max_samples:
            break
        imgs = batch["image"].to(device, non_blocking=True)
        model.encode(imgs)
        total += imgs.shape[0]

    for h in handles:
        h.remove()

    result: Dict[str, np.ndarray] = {}
    for name in layer_names:
        result[name] = torch.cat(activations[name], dim=0)[:max_samples].numpy()
    return result


@torch.no_grad()
def extract_mae_layer_features(
    model,
    loader: DataLoader,
    device: torch.device,
    layer_indices: List[int],
    max_samples: int = 2048,
) -> Dict[int, np.ndarray]:
    """
    Extract [CLS] token from specified MAE ViT transformer blocks.
    """
    model.eval()
    activations: Dict[int, List] = {i: [] for i in layer_indices}
    handles = []

    def make_hook(layer_idx):
        def hook(module, inp, out):
            cls = out[:, 0].detach().cpu().float()  # [CLS] token
            activations[layer_idx].append(cls)
        return hook

    for idx in layer_indices:
        h = model.encoder.blocks[idx - 1].register_forward_hook(make_hook(idx))
        handles.append(h)

    total = 0
    for batch in tqdm(loader, desc="MAE layer extraction", leave=False):
        if total >= max_samples:
            break
        imgs = batch["image"].to(device, non_blocking=True)
        model.encode(imgs)
        total += imgs.shape[0]

    for h in handles:
        h.remove()

    result: Dict[int, np.ndarray] = {}
    for idx in layer_indices:
        result[idx] = torch.cat(activations[idx], dim=0)[:max_samples].numpy()
    return result


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main(cfg, simclr_ckpt: str, mae_ckpt: str) -> None:
    seed_everything(cfg.project.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    output_dir = os.path.join(cfg.project.output_dir, "figures")
    os.makedirs(output_dir, exist_ok=True)

    # ── Load models ───────────────────────────────────────────────────────
    from models.simclr import build_simclr
    from models.mae import build_mae

    simclr_cfg = OmegaConf.load("configs/simclr.yaml")
    simclr = build_simclr(simclr_cfg).to(device)
    ckpt = torch.load(simclr_ckpt, map_location=device)
    simclr.load_state_dict(ckpt["model"])
    simclr.eval()

    mae_cfg = OmegaConf.load("configs/mae.yaml")
    mae = build_mae(mae_cfg).to(device)
    ckpt = torch.load(mae_ckpt, map_location=device)
    mae.load_state_dict(ckpt["model"])
    mae.eval()

    # ── Data ─────────────────────────────────────────────────────────────
    aug_cfg = OmegaConf.create({
        "crop_size": 224,
        "normalize_mean": [0.485, 0.456, 0.406],
        "normalize_std": [0.229, 0.224, 0.225],
    })
    transform = get_eval_transform(aug_cfg)
    val_ds = build_dataset(cfg, split="val", transform=transform)
    loader = DataLoader(val_ds, batch_size=128, num_workers=cfg.data.num_workers)

    max_samples = 2048
    mae_layer_indices = [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12]

    print("Extracting SimCLR layer features...")
    simclr_feats = extract_simclr_layer_features(simclr, loader, device, max_samples)

    print("Extracting MAE layer features...")
    mae_feats = extract_mae_layer_features(mae, loader, device, mae_layer_indices, max_samples)

    # ── Compute CKA matrix ────────────────────────────────────────────────
    simclr_layer_names = ["layer1", "layer2", "layer3", "layer4"]
    cka_matrix = np.zeros((len(simclr_layer_names), len(mae_layer_indices)))

    print("Computing CKA matrix...")
    for i, slayer in enumerate(simclr_layer_names):
        for j, mlayer in enumerate(mae_layer_indices):
            X = simclr_feats[slayer]
            Y = mae_feats[mlayer]
            n = min(X.shape[0], Y.shape[0])
            cka = linear_cka(X[:n], Y[:n])
            cka_matrix[i, j] = cka
        print(f"  SimCLR {slayer}: done")

    # ── Plot ──────────────────────────────────────────────────────────────
    fig, ax = plt.subplots(figsize=(14, 5))
    sns.heatmap(
        cka_matrix,
        ax=ax,
        xticklabels=[f"ViT-L{l}" for l in mae_layer_indices],
        yticklabels=[f"ResNet-{n}" for n in simclr_layer_names],
        vmin=0.0, vmax=1.0,
        cmap="Blues",
        annot=True, fmt=".2f",
        annot_kws={"size": 9},
        linewidths=0.5,
        cbar_kws={"label": "Linear CKA"},
    )
    ax.set_xlabel("MAE ViT Block", fontsize=12)
    ax.set_ylabel("SimCLR ResNet Block", fontsize=12)
    ax.set_title("CKA: SimCLR (ResNet-50) × MAE (ViT-Base) Layer Similarity", fontsize=13)
    plt.tight_layout()

    save_path = os.path.join(output_dir, "cka_heatmap.png")
    fig.savefig(save_path, dpi=200, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved CKA heatmap → {save_path}")

    # Save matrix
    np.save(os.path.join(output_dir, "cka_matrix.npy"), cka_matrix)

    try:
        import wandb
        if cfg.logging.wandb:
            wandb.init(project=cfg.project.name, name="cka_analysis", reinit=True)
            wandb.log({"cka_heatmap": wandb.Image(save_path)})
            wandb.finish()
    except Exception:
        pass


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def parse_args():
    parser = argparse.ArgumentParser(description="CKA analysis between SimCLR and MAE")
    parser.add_argument("--config", type=str, default="configs/eval.yaml")
    parser.add_argument("--simclr_ckpt", type=str, required=True)
    parser.add_argument("--mae_ckpt", type=str, required=True)
    parser.add_argument("overrides", nargs="*")
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    cfg = OmegaConf.load(args.config)
    if args.overrides:
        cfg = OmegaConf.merge(cfg, OmegaConf.from_dotlist(args.overrides))
    main(cfg, args.simclr_ckpt, args.mae_ckpt)
