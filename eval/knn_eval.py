"""
eval/knn_eval.py
----------------
k-NN evaluation using cosine similarity (no training).

- k ∈ {5, 20, 50}
- Uses pre-extracted features or runs extraction on-the-fly
- Reports accuracy per k

Usage
-----
  python eval/knn_eval.py --config configs/eval.yaml \\
         --checkpoint checkpoints/simclr/best.pt \\
         --model_type simclr
"""

import os
import sys
import argparse
import json
from pathlib import Path
from typing import Dict, List

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
from omegaconf import OmegaConf
from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from data.utils import seed_everything
from data.rod_dataset import build_dataset, ROD_CLASSES
from data.augmentations import get_eval_transform


# ---------------------------------------------------------------------------
# Feature extraction (shared utility)
# ---------------------------------------------------------------------------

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
            feats = F.normalize(feats, dim=-1)  # L2 norm for cosine similarity
        all_feats.append(feats.cpu().float().numpy())
        all_labels.append(labels.numpy())
    return np.concatenate(all_feats, 0), np.concatenate(all_labels, 0)


# ---------------------------------------------------------------------------
# k-NN classification
# ---------------------------------------------------------------------------

def knn_predict(
    train_feats: np.ndarray,
    train_labels: np.ndarray,
    val_feats: np.ndarray,
    k: int,
    chunk_size: int = 512,
) -> np.ndarray:
    """
    Cosine k-NN classification.

    Operates in chunks to avoid OOM for large feature sets.
    Features must be L2-normalised (then dot product = cosine similarity).

    Returns predicted labels (N_val,).
    """
    n_val = val_feats.shape[0]
    preds = np.zeros(n_val, dtype=np.int64)

    train_t = torch.from_numpy(train_feats)   # (N_train, D)
    val_t = torch.from_numpy(val_feats)       # (N_val, D)
    train_lbl = torch.from_numpy(train_labels.astype(np.int64))

    for start in range(0, n_val, chunk_size):
        end = min(start + chunk_size, n_val)
        q = val_t[start:end]                  # (chunk, D)
        sims = torch.mm(q, train_t.t())       # (chunk, N_train) — cosine similarity
        topk_sims, topk_idx = sims.topk(k, dim=1)  # (chunk, k)
        topk_labels = train_lbl[topk_idx]     # (chunk, k)

        # Majority vote (weighted by similarity)
        # For each query: sum similarities per class, pick argmax
        num_classes = int(train_labels.max() + 1)
        vote_scores = torch.zeros(end - start, num_classes)
        for j in range(k):
            vote_scores.scatter_add_(
                1,
                topk_labels[:, j].unsqueeze(1),
                topk_sims[:, j].unsqueeze(1),
            )
        preds[start:end] = vote_scores.argmax(dim=1).numpy()

    return preds


def knn_accuracy(
    train_feats: np.ndarray,
    train_labels: np.ndarray,
    val_feats: np.ndarray,
    val_labels: np.ndarray,
    k_values: List[int],
) -> Dict[int, float]:
    """Run k-NN for each k in k_values and return accuracy dict."""
    results = {}
    # Mask out unlabelled samples
    valid_val = val_labels != -1
    val_feats_clean = val_feats[valid_val]
    val_labels_clean = val_labels[valid_val]

    valid_train = train_labels != -1
    train_feats_clean = train_feats[valid_train]
    train_labels_clean = train_labels[valid_train]

    for k in k_values:
        print(f"  Running {k}-NN...")
        preds = knn_predict(train_feats_clean, train_labels_clean, val_feats_clean, k=k)
        acc = (preds == val_labels_clean).mean()
        results[k] = float(acc)
        print(f"    k={k:3d} → accuracy={acc:.4f}")

    return results


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main(cfg, checkpoint_path: str, model_type: str) -> Dict:
    seed_everything(cfg.project.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    os.makedirs(cfg.project.output_dir, exist_ok=True)

    # ── Load model ────────────────────────────────────────────────────────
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
        raise ValueError(f"Unknown model_type: {model_type}")

    ckpt = torch.load(checkpoint_path, map_location=device)
    model.load_state_dict(ckpt["model"])
    model.eval()

    # ── Datasets ──────────────────────────────────────────────────────────
    aug_cfg = OmegaConf.create({"crop_size": 224, "normalize_mean": [0.485, 0.456, 0.406],
                                 "normalize_std": [0.229, 0.224, 0.225]})
    transform = get_eval_transform(aug_cfg)
    train_ds = build_dataset(cfg, split="train", transform=transform)
    val_ds = build_dataset(cfg, split="val", transform=transform)

    train_loader = DataLoader(train_ds, batch_size=256, num_workers=cfg.data.num_workers)
    val_loader = DataLoader(val_ds, batch_size=256, num_workers=cfg.data.num_workers)

    print("Extracting train features...")
    train_feats, train_labels = extract_features(model, train_loader, device)
    print("Extracting val features...")
    val_feats, val_labels = extract_features(model, val_loader, device)

    # ── k-NN ─────────────────────────────────────────────────────────────
    print("\nRunning k-NN evaluation...")
    results = knn_accuracy(
        train_feats, train_labels,
        val_feats, val_labels,
        k_values=list(cfg.knn.k_values),
    )

    # ── Save ──────────────────────────────────────────────────────────────
    out = {"model_type": model_type, "checkpoint": checkpoint_path, "knn": results}
    out_path = os.path.join(cfg.project.output_dir, f"knn_{model_type}.json")
    with open(out_path, "w") as f:
        json.dump(out, f, indent=2)
    print(f"Saved → {out_path}")

    # ── W&B ───────────────────────────────────────────────────────────────
    try:
        import wandb
        if cfg.logging.wandb:
            wandb.init(project=cfg.project.name, name=f"knn_{model_type}", reinit=True)
            for k, acc in results.items():
                wandb.log({f"knn/{model_type}/k{k}": acc})
            wandb.finish()
    except Exception:
        pass

    return out


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def parse_args():
    parser = argparse.ArgumentParser(description="k-NN evaluation")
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
