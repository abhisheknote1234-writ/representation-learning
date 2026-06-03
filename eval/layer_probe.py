"""
eval/layer_probe.py
-------------------
Layer-wise linear probing for the MAE ViT encoder.

Registers forward hooks on ViT transformer blocks at layers [3, 6, 9, 12],
trains a linear probe on each layer's [CLS] token, and plots accuracy vs depth.

Usage
-----
  python eval/layer_probe.py --config configs/eval.yaml \\
         --checkpoint checkpoints/mae/best.pt
"""

import os
import sys
import argparse
import json
from pathlib import Path
from typing import Dict, List

import numpy as np
import torch
from torch.utils.data import DataLoader
from omegaconf import OmegaConf
from tqdm import tqdm
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from data.utils import seed_everything
from data.rod_dataset import build_dataset, ROD_CLASSES
from data.augmentations import get_eval_transform


# ---------------------------------------------------------------------------
# Feature extraction with layer hooks
# ---------------------------------------------------------------------------

@torch.no_grad()
def extract_layer_features(
    model,
    loader: DataLoader,
    device: torch.device,
    layer_indices: List[int],
    use_amp: bool = True,
) -> Dict[int, np.ndarray]:
    """
    Run encoder with hooks on specified transformer blocks.

    Returns
    -------
    dict mapping layer_index → (N, D) feature array
    labels : (N,)
    """
    model.eval()

    # Register hooks
    activations: Dict[int, List] = {i: [] for i in layer_indices}
    handles = []

    encoder = model.encoder  # ViTEncoder

    def make_hook(layer_idx: int):
        def hook(module, inp, out):
            # out: (B, 1+N_patches, D) — extract [CLS] token
            cls_token = out[:, 0].detach().cpu().float()
            activations[layer_idx].append(cls_token)
        return hook

    for idx in layer_indices:
        # ViT blocks are 0-indexed in encoder.blocks; user provides 1-indexed
        h = encoder.blocks[idx - 1].register_forward_hook(make_hook(idx))
        handles.append(h)

    all_labels = []
    for batch in tqdm(loader, desc="Extracting layer features", leave=False):
        imgs = batch["image"].to(device, non_blocking=True)
        labels = batch["label"]
        with torch.cuda.amp.autocast(enabled=use_amp):
            # Full forward (no masking) — hooks fire at each block
            model.encode(imgs)
        all_labels.append(labels.numpy())

    # Remove hooks
    for h in handles:
        h.remove()

    labels = np.concatenate(all_labels, axis=0)
    layer_feats: Dict[int, np.ndarray] = {}
    for idx in layer_indices:
        layer_feats[idx] = torch.cat(activations[idx], dim=0).numpy()

    return layer_feats, labels


# ---------------------------------------------------------------------------
# Linear probe per layer
# ---------------------------------------------------------------------------

def probe_layer(
    train_feats: np.ndarray,
    train_labels: np.ndarray,
    val_feats: np.ndarray,
    val_labels: np.ndarray,
    seed: int = 42,
    max_iter: int = 500,
) -> float:
    """Train a logistic regression on layer features, return val accuracy."""
    # Remove unlabelled
    valid_train = train_labels != -1
    valid_val = val_labels != -1
    X_train = train_feats[valid_train]
    y_train = train_labels[valid_train]
    X_val = val_feats[valid_val]
    y_val = val_labels[valid_val]

    scaler = StandardScaler()
    X_train = scaler.fit_transform(X_train)
    X_val = scaler.transform(X_val)

    clf = LogisticRegression(
        max_iter=max_iter,
        C=1.0,
        solver="lbfgs",
        n_jobs=-1,
        random_state=seed,
    )
    clf.fit(X_train, y_train)
    preds = clf.predict(X_val)
    return float(accuracy_score(y_val, preds))


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main(cfg, checkpoint_path: str) -> Dict:
    seed_everything(cfg.project.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    os.makedirs(cfg.project.output_dir, exist_ok=True)

    # ── Load MAE model ────────────────────────────────────────────────────
    from models.mae import build_mae
    m_cfg = OmegaConf.load("configs/mae.yaml")
    model = build_mae(m_cfg).to(device)
    ckpt = torch.load(checkpoint_path, map_location=device)
    model.load_state_dict(ckpt["model"])
    model.eval()

    layer_indices = list(cfg.layer_probe.vit_layers)
    print(f"Layer-wise probing at layers: {layer_indices}")

    aug_cfg = OmegaConf.create({"crop_size": 224, "normalize_mean": [0.485, 0.456, 0.406],
                                 "normalize_std": [0.229, 0.224, 0.225]})
    transform = get_eval_transform(aug_cfg)

    train_ds = build_dataset(cfg, split="train", transform=transform)
    val_ds = build_dataset(cfg, split="val", transform=transform)
    train_loader = DataLoader(train_ds, batch_size=128, num_workers=cfg.data.num_workers)
    val_loader = DataLoader(val_ds, batch_size=128, num_workers=cfg.data.num_workers)

    print("Extracting train layer features...")
    train_layer_feats, train_labels = extract_layer_features(
        model, train_loader, device, layer_indices
    )
    print("Extracting val layer features...")
    val_layer_feats, val_labels = extract_layer_features(
        model, val_loader, device, layer_indices
    )

    # ── Probe each layer ──────────────────────────────────────────────────
    layer_accuracies: Dict[int, float] = {}
    for idx in layer_indices:
        print(f"Probing layer {idx}...")
        acc = probe_layer(
            train_layer_feats[idx], train_labels,
            val_layer_feats[idx], val_labels,
            seed=cfg.project.seed,
            max_iter=cfg.layer_probe.max_iter,
        )
        layer_accuracies[idx] = acc
        print(f"  Layer {idx:2d} → accuracy = {acc:.4f}")

    # ── Plot ──────────────────────────────────────────────────────────────
    try:
        import matplotlib.pyplot as plt
        fig, ax = plt.subplots(figsize=(7, 5))
        layers = sorted(layer_accuracies.keys())
        accs = [layer_accuracies[l] for l in layers]
        ax.plot(layers, accs, "o-", linewidth=2, markersize=8, color="steelblue")
        ax.set_xlabel("ViT Block Depth", fontsize=12)
        ax.set_ylabel("Linear Probe Accuracy", fontsize=12)
        ax.set_title("MAE: Linear Probe Accuracy vs ViT Layer Depth", fontsize=13)
        ax.set_xticks(layers)
        ax.grid(True, alpha=0.3)
        plot_path = os.path.join(cfg.project.output_dir, "layer_probe_curve.png")
        fig.savefig(plot_path, dpi=150, bbox_inches="tight")
        plt.close(fig)
        print(f"Saved plot → {plot_path}")
    except Exception as e:
        print(f"Plotting failed: {e}")

    results = {
        "model_type": "mae",
        "checkpoint": checkpoint_path,
        "layer_accuracies": {str(k): v for k, v in layer_accuracies.items()},
    }
    out_path = os.path.join(cfg.project.output_dir, "layer_probe_mae.json")
    with open(out_path, "w") as f:
        json.dump(results, f, indent=2)
    print(f"Saved → {out_path}")

    try:
        import wandb
        if cfg.logging.wandb:
            wandb.init(project=cfg.project.name, name="layer_probe_mae", reinit=True)
            for layer, acc in layer_accuracies.items():
                wandb.log({"layer_probe/mae/accuracy": acc, "layer": layer})
            wandb.finish()
    except Exception:
        pass

    return results


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def parse_args():
    parser = argparse.ArgumentParser(description="Layer-wise ViT probing (MAE)")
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
