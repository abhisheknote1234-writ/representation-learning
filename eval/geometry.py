"""
eval/geometry.py
----------------
Geometry metrics for representation quality:

1. Alignment     — mean cosine similarity of positive pairs
2. Uniformity    — log mean pairwise Gaussian kernel (σ=0.5)
3. Intrinsic dim — Participation Ratio from PCA: PR = (Σλ_i)² / Σλ_i²
4. Dead dims     — count of dimensions with variance < threshold

Usage
-----
  python eval/geometry.py --config configs/eval.yaml \\
         --checkpoint checkpoints/simclr/best.pt \\
         --model_type simclr
"""

import os
import sys
import argparse
import json
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
from omegaconf import OmegaConf
from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from data.utils import seed_everything
from data.rod_dataset import build_dataset
from data.augmentations import SimCLRAugmentation, get_eval_transform


# ---------------------------------------------------------------------------
# Feature extraction for eval
# ---------------------------------------------------------------------------

@torch.no_grad()
def extract_features_dual(model, loader, device, use_amp=True):
    """
    Extract both raw and L2-normalised features.

    Returns
    -------
    feats_raw  : (N, D) — un-normalised backbone output
    feats_norm : (N, D) — L2-normalised
    """
    model.eval()
    all_raw, all_norm = [], []
    for batch in tqdm(loader, desc="Extracting", leave=False):
        imgs = batch["image"].to(device, non_blocking=True)
        use_amp_cuda = use_amp and device.type == "cuda"
        with torch.cuda.amp.autocast(enabled=use_amp_cuda):
            feats = model.encode(imgs)
            raw = feats.cpu().float().numpy()
            normed = F.normalize(feats, dim=-1).cpu().float().numpy()
        all_raw.append(raw)
        all_norm.append(normed)
    return np.concatenate(all_raw, 0), np.concatenate(all_norm, 0)


@torch.no_grad()
def extract_positive_pairs(model, loader, device, n_pairs=2048, use_amp=True):
    """
    Collect (z1, z2) positive pairs from the SimCLR augmentation pipeline.
    Only valid for SimCLR / Hybrid models.
    """
    model.eval()
    z1_list, z2_list = [], []
    for batch in tqdm(loader, desc="Extracting pairs", leave=False):
        if len(z1_list) * loader.batch_size >= n_pairs:
            break
        views = batch["image"]
        x1, x2 = views[0].to(device), views[1].to(device)
        use_amp_cuda = use_amp and device.type == "cuda"
        with torch.cuda.amp.autocast(enabled=use_amp_cuda):
            if hasattr(model, "projector"):
                # SimCLR / Hybrid
                h1 = model.encode(x1)
                h2 = model.encode(x2)
            else:
                h1 = model.encode(x1)
                h2 = model.encode(x2)
            z1 = F.normalize(h1, dim=-1)
            z2 = F.normalize(h2, dim=-1)
        z1_list.append(z1.cpu().float())
        z2_list.append(z2.cpu().float())
    z1_all = torch.cat(z1_list, dim=0)[:n_pairs]
    z2_all = torch.cat(z2_list, dim=0)[:n_pairs]
    return z1_all.numpy(), z2_all.numpy()


# ---------------------------------------------------------------------------
# Metric implementations
# ---------------------------------------------------------------------------

def compute_alignment(z1: np.ndarray, z2: np.ndarray) -> float:
    """Mean cosine similarity of corresponding positive pairs."""
    cos_sim = (z1 * z2).sum(axis=1)   # dot product of L2-normalised vectors
    return float(cos_sim.mean())


def compute_uniformity(z: np.ndarray, sigma: float = 0.5) -> float:
    """
    log mean pairwise Gaussian kernel.

    L_unif = log E[exp(-2σ² ||z_i - z_j||²)]
    """
    z_t = torch.from_numpy(z)
    sq_dists = torch.pdist(z_t, p=2).pow(2)
    return float(sq_dists.mul(-2 * sigma ** 2).exp().mean().log().item())


def compute_participation_ratio(feats: np.ndarray) -> float:
    """
    Intrinsic dimensionality via PCA participation ratio.

    PR = (Σλ_i)² / Σλ_i²
    where λ_i are eigenvalues of the covariance matrix.
    """
    # Centre features
    feats_centred = feats - feats.mean(axis=0, keepdims=True)
    # Compute PCA via SVD (more numerically stable than direct covariance)
    U, s, Vt = np.linalg.svd(feats_centred, full_matrices=False)
    eigenvalues = s ** 2  # proportional to variance explained
    pr = (eigenvalues.sum() ** 2) / (eigenvalues ** 2).sum()
    return float(pr)


def count_dead_dimensions(feats: np.ndarray, threshold: float = 0.01) -> int:
    """Count dimensions whose variance across the dataset is < threshold."""
    variances = feats.var(axis=0)
    adjusted_threshold = threshold / feats.shape[1]
    return int((variances < adjusted_threshold).sum())


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main(cfg, checkpoint_path: str, model_type: str) -> dict:
    seed_everything(cfg.project.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    os.makedirs(cfg.project.output_dir, exist_ok=True)

    # ── Model ────────────────────────────────────────────────────────────
    if model_type == "simclr":
        from models.simclr import build_simclr
        m_cfg = OmegaConf.load("configs/simclr.yaml")
        model = build_simclr(m_cfg).to(device)
    elif model_type == "mae":
        from models.mae import build_mae
        m_cfg = OmegaConf.load("configs/mae.yaml")
        model = build_mae(m_cfg).to(device)
    elif model_type == "hybrid":
        from models.hybrid import build_hybrid
        m_cfg = OmegaConf.load("configs/hybrid.yaml")
        model = build_hybrid(m_cfg).to(device)
    else:
        raise ValueError(model_type)

    ckpt = torch.load(checkpoint_path, map_location=device)
    model.load_state_dict(ckpt["model"])
    model.eval()

    aug_cfg = OmegaConf.create({"crop_size": 224, "normalize_mean": [0.485, 0.456, 0.406],
                                 "normalize_std": [0.229, 0.224, 0.225]})
    eval_transform = get_eval_transform(aug_cfg)
    val_ds = build_dataset(cfg, split="val", transform=eval_transform)
    val_loader = DataLoader(val_ds, batch_size=256, num_workers=cfg.data.num_workers)

    print("Extracting eval features...")
    feats_raw, feats_norm = extract_features_dual(model, val_loader, device)
    print(f"Features shape: {feats_raw.shape}")

    # ── Uniformity (on L2-normalised features — defined on the sphere) ────
    n_geo = cfg.geometry.alignment_n_pairs
    rng = np.random.RandomState(cfg.project.seed)
    idx = rng.choice(len(feats_norm), min(n_geo, len(feats_norm)), replace=False)
    feats_sub_norm = feats_norm[idx]

    uniformity = compute_uniformity(feats_sub_norm, sigma=cfg.geometry.uniformity_sigma)

    # ── PR & Dead dims (on raw features — measures representation geometry) ─
    pr = compute_participation_ratio(feats_raw)
    dead_dims = count_dead_dimensions(feats_raw, threshold=cfg.geometry.dead_dim_threshold)

    print(f"\nGeometry Metrics:")
    print(f"  Uniformity      = {uniformity:.4f}")
    print(f"  Participation R = {pr:.1f}")
    print(f"  Dead dims       = {dead_dims}")

    # ── Alignment (only for contrastive models with two-view augmentation) ──
    alignment = None
    if model_type in ("simclr", "hybrid"):
        simclr_aug_cfg = OmegaConf.load("configs/simclr.yaml")
        pair_transform = SimCLRAugmentation(simclr_aug_cfg.augmentation)
        pair_ds = build_dataset(cfg, split="val", transform=pair_transform)
        pair_loader = DataLoader(pair_ds, batch_size=256, num_workers=cfg.data.num_workers)
        print("Extracting positive pairs for alignment...")
        z1, z2 = extract_positive_pairs(
            model, pair_loader, device,
            n_pairs=cfg.geometry.alignment_n_pairs,
        )
        alignment = compute_alignment(z1, z2)
        print(f"  Alignment       = {alignment:.4f}")

    results = {
        "model_type": model_type,
        "checkpoint": checkpoint_path,
        "uniformity": uniformity,
        "participation_ratio": pr,
        "dead_dimensions": dead_dims,
        "alignment": alignment,
        "n_features": feats_raw.shape[0],
        "feature_dim": feats_raw.shape[1],
    }

    out_path = os.path.join(cfg.project.output_dir, f"geometry_{model_type}.json")
    with open(out_path, "w") as f:
        json.dump(results, f, indent=2)
    print(f"Saved -> {out_path}")

    try:
        import wandb
        if cfg.logging.wandb:
            wandb.init(project=cfg.project.name, name=f"geometry_{model_type}", reinit=True)
            log = {
                f"geometry/{model_type}/uniformity": uniformity,
                f"geometry/{model_type}/participation_ratio": pr,
                f"geometry/{model_type}/dead_dimensions": dead_dims,
            }
            if alignment is not None:
                log[f"geometry/{model_type}/alignment"] = alignment
            wandb.log(log)
            wandb.finish()
    except Exception:
        pass

    return results


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def parse_args():
    parser = argparse.ArgumentParser(description="Geometry metrics evaluation")
    parser.add_argument("--config", type=str, default="configs/eval.yaml")
    parser.add_argument("--checkpoint", type=str, required=True)
    parser.add_argument("--model_type", type=str, choices=["simclr", "mae", "hybrid"],
                        required=True)
    parser.add_argument("overrides", nargs="*")
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    cfg = OmegaConf.load(args.config)
    if args.overrides:
        cfg = OmegaConf.merge(cfg, OmegaConf.from_dotlist(args.overrides))
    main(cfg, args.checkpoint, args.model_type)
