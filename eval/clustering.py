"""
eval/clustering.py
------------------
Clustering evaluation using k-Means (k=25, matching ROD class count).

Metrics
-------
- NMI  (Normalised Mutual Information)
- ARI  (Adjusted Rand Index)
- Cluster purity
- Per-class cluster assignment confusion matrix

Usage
-----
  python eval/clustering.py --config configs/eval.yaml \\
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
from torch.utils.data import DataLoader
from omegaconf import OmegaConf
from tqdm import tqdm
from sklearn.cluster import KMeans
from sklearn.metrics import (
    normalized_mutual_info_score,
    adjusted_rand_score,
    confusion_matrix,
)

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from data.utils import seed_everything
from data.rod_dataset import build_dataset, ROD_CLASSES
from data.augmentations import get_eval_transform


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def cluster_purity(labels_true: np.ndarray, labels_pred: np.ndarray) -> float:
    """
    Cluster purity: for each cluster, find the majority class and sum those counts.
    purity = Σ_k max_j |C_k ∩ S_j| / N
    """
    cm = confusion_matrix(labels_true, labels_pred)
    # cm[i, j] = number of samples of true class i assigned to cluster j
    # For purity: for each cluster (column), take the max over true classes
    purity = cm.max(axis=0).sum() / labels_true.shape[0]
    return float(purity)


@torch.no_grad()
def extract_features(model, loader, device, use_amp=True):
    model.eval()
    all_feats, all_labels = [], []
    for batch in tqdm(loader, desc="Extracting features", leave=False):
        imgs = batch["image"].to(device, non_blocking=True)
        labels = batch["label"]
        use_amp_cuda = use_amp and device.type == "cuda"
        with torch.cuda.amp.autocast(enabled=use_amp_cuda):
            feats = model.encode(imgs)
            feats = torch.nn.functional.normalize(feats, dim=-1)
        all_feats.append(feats.cpu().float().numpy())
        all_labels.append(labels.numpy())
    return np.concatenate(all_feats, 0), np.concatenate(all_labels, 0)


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

    # ── Data ─────────────────────────────────────────────────────────────
    aug_cfg = OmegaConf.create({"crop_size": 224, "normalize_mean": [0.485, 0.456, 0.406],
                                 "normalize_std": [0.229, 0.224, 0.225]})
    transform = get_eval_transform(aug_cfg)
    val_ds = build_dataset(cfg, split="val", transform=transform)
    val_loader = DataLoader(val_ds, batch_size=256, num_workers=cfg.data.num_workers)

    print("Extracting val features for clustering...")
    feats, labels = extract_features(model, val_loader, device)

    # Remove unlabelled
    valid = labels != -1
    feats = feats[valid]
    labels = labels[valid]
    print(f"Features: {feats.shape}, unique classes: {len(np.unique(labels))}")

    # ── k-Means ───────────────────────────────────────────────────────────
    print(f"Running k-Means (k={cfg.clustering.n_clusters})...")
    km = KMeans(
        n_clusters=cfg.clustering.n_clusters,
        n_init=cfg.clustering.n_init,
        max_iter=cfg.clustering.max_iter,
        random_state=cfg.project.seed,
    )
    cluster_labels = km.fit_predict(feats)

    # ── Metrics ──────────────────────────────────────────────────────────
    nmi = normalized_mutual_info_score(labels, cluster_labels, average_method="arithmetic")
    ari = adjusted_rand_score(labels, cluster_labels)
    purity = cluster_purity(labels, cluster_labels)

    print(f"\nClustering Metrics:")
    print(f"  NMI     = {nmi:.4f}")
    print(f"  ARI     = {ari:.4f}")
    print(f"  Purity  = {purity:.4f}")

    # ── Per-class confusion matrix ────────────────────────────────────────
    cm = confusion_matrix(labels, cluster_labels, labels=list(range(len(ROD_CLASSES))))
    cm_list = cm.tolist()

    # Per-class purity (fraction of cluster occupied by true class)
    per_class_purity = {}
    for cls_idx, cls_name in enumerate(ROD_CLASSES):
        cls_mask = (labels == cls_idx)
        if cls_mask.sum() == 0:
            per_class_purity[cls_name] = 0.0
            continue
        cls_clusters = cluster_labels[cls_mask]
        # Find dominant cluster count for this class
        best_cluster_count = np.bincount(cls_clusters, minlength=cfg.clustering.n_clusters).max()
        per_class_purity[cls_name] = float(best_cluster_count) / max(1, cls_mask.sum())

    # ── Save ──────────────────────────────────────────────────────────────
    results = {
        "model_type": model_type,
        "checkpoint": checkpoint_path,
        "n_clusters": int(cfg.clustering.n_clusters),
        "NMI": float(nmi),
        "ARI": float(ari),
        "purity": float(purity),
        "per_class_purity": per_class_purity,
        "confusion_matrix": cm_list,
        "class_names": ROD_CLASSES,
    }
    out_path = os.path.join(cfg.project.output_dir, f"clustering_{model_type}.json")
    with open(out_path, "w") as f:
        json.dump(results, f, indent=2)
    print(f"Saved → {out_path}")

    # ── W&B ───────────────────────────────────────────────────────────────
    try:
        import wandb
        if cfg.logging.wandb:
            wandb.init(project=cfg.project.name, name=f"clustering_{model_type}", reinit=True)
            wandb.log({
                f"clustering/{model_type}/NMI": nmi,
                f"clustering/{model_type}/ARI": ari,
                f"clustering/{model_type}/purity": purity,
            })
            wandb.finish()
    except Exception:
        pass

    return results


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def parse_args():
    parser = argparse.ArgumentParser(description="k-Means clustering evaluation")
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
