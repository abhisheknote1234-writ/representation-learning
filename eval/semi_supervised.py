"""
eval/semi_supervised.py
-----------------------
Semi-supervised benchmark comparing SSL pre-training vs supervised baseline.

Protocol:
  1. SSL model: freeze encoder → train linear head at each label fraction
  2. Supervised baseline: train ResNet-50 from scratch at each label fraction
  3. Plot label efficiency curves for SimCLR, MAE, and supervised baseline

Usage
-----
  python eval/semi_supervised.py --config configs/eval.yaml \\
         --simclr_ckpt checkpoints/simclr/best.pt \\
         --mae_ckpt    checkpoints/mae/best.pt
"""

import os
import sys
import argparse
import json
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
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
from models.backbones import ResNet50Backbone


# ---------------------------------------------------------------------------
# Feature extraction
# ---------------------------------------------------------------------------

@torch.no_grad()
def extract_features(model, loader, device, use_amp=True):
    model.eval()
    all_feats, all_labels = [], []
    for batch in tqdm(loader, desc="Extracting", leave=False):
        imgs = batch["image"].to(device, non_blocking=True)
        with torch.cuda.amp.autocast(enabled=use_amp):
            feats = model.encode(imgs)
        all_feats.append(feats.cpu().float().numpy())
        all_labels.append(batch["label"].numpy())
    return np.concatenate(all_feats, 0), np.concatenate(all_labels, 0)


# ---------------------------------------------------------------------------
# SSL linear probe at a label fraction
# ---------------------------------------------------------------------------

def ssl_linear_probe_at_fraction(
    train_feats: np.ndarray,
    train_labels: np.ndarray,
    val_feats: np.ndarray,
    val_labels: np.ndarray,
    label_fraction: float,
    seed: int = 42,
    max_iter: int = 1000,
) -> float:
    """Stratified subsample + LogisticRegression → val accuracy."""
    rng = np.random.RandomState(seed)

    if label_fraction < 1.0:
        indices = []
        for cls in np.unique(train_labels[train_labels != -1]):
            cls_idx = np.where(train_labels == cls)[0]
            n_keep = max(1, int(len(cls_idx) * label_fraction))
            indices.extend(rng.choice(cls_idx, n_keep, replace=False).tolist())
        X_train = train_feats[indices]
        y_train = train_labels[indices]
    else:
        X_train = train_feats
        y_train = train_labels

    valid_train = y_train != -1
    valid_val = val_labels != -1
    X_train = X_train[valid_train]
    y_train = y_train[valid_train]
    X_val = val_feats[valid_val]
    y_val = val_labels[valid_val]

    scaler = StandardScaler()
    X_train = scaler.fit_transform(X_train)
    X_val = scaler.transform(X_val)

    clf = LogisticRegression(max_iter=max_iter, C=1.0, solver="lbfgs",
                              n_jobs=-1, random_state=seed)
    clf.fit(X_train, y_train)
    return float(accuracy_score(y_val, clf.predict(X_val)))


# ---------------------------------------------------------------------------
# Supervised ResNet-50 trained from scratch at each label fraction
# ---------------------------------------------------------------------------

class SupervisedResNet50(nn.Module):
    """ResNet-50 from scratch with a classification head."""

    def __init__(self, num_classes: int = 25) -> None:
        super().__init__()
        self.backbone = ResNet50Backbone(pretrained=False)
        self.head = nn.Linear(2048, num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.backbone(x)
        return self.head(h)


def train_supervised_baseline(
    cfg,
    device: torch.device,
    label_fraction: float,
    num_epochs: int = 50,
    seed: int = 42,
) -> float:
    """
    Train a supervised ResNet-50 from scratch with `label_fraction` of labels.
    Returns final validation accuracy.
    """
    seed_everything(seed)

    from torchvision import transforms
    train_transform = transforms.Compose([
        transforms.RandomResizedCrop(224, scale=(0.5, 1.0)),
        transforms.RandomHorizontalFlip(),
        transforms.ColorJitter(0.4, 0.4, 0.4, 0.1),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ])
    aug_cfg = OmegaConf.create({"crop_size": 224, "normalize_mean": [0.485, 0.456, 0.406],
                                 "normalize_std": [0.229, 0.224, 0.225]})
    val_transform = get_eval_transform(aug_cfg)

    train_ds = build_dataset(cfg, split="train", transform=train_transform,
                             label_fraction=label_fraction)
    val_ds = build_dataset(cfg, split="val", transform=val_transform)

    # Remove unlabelled from train
    valid_train = [i for i in range(len(train_ds)) if train_ds.labels[i] != -1]
    train_ds_filtered = torch.utils.data.Subset(train_ds, valid_train)

    train_loader = DataLoader(train_ds_filtered, batch_size=64, shuffle=True,
                              num_workers=cfg.data.num_workers, drop_last=True)
    val_loader = DataLoader(val_ds, batch_size=256, num_workers=cfg.data.num_workers)

    model = SupervisedResNet50(num_classes=len(ROD_CLASSES)).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
    criterion = nn.CrossEntropyLoss()
    scaler = torch.cuda.amp.GradScaler()

    best_acc = 0.0
    for epoch in range(num_epochs):
        model.train()
        for batch in train_loader:
            imgs = batch["image"].to(device, non_blocking=True)
            labels = batch["label"].to(device)
            valid = labels != -1
            if valid.sum() == 0:
                continue
            imgs, labels = imgs[valid], labels[valid]
            with torch.cuda.amp.autocast():
                logits = model(imgs)
                loss = criterion(logits, labels)
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            optimizer.zero_grad()

        # Validate
        model.eval()
        all_preds, all_labels = [], []
        with torch.no_grad():
            for batch in val_loader:
                imgs = batch["image"].to(device)
                lbl = batch["label"]
                valid = lbl != -1
                if valid.sum() == 0:
                    continue
                with torch.cuda.amp.autocast():
                    logits = model(imgs[valid])
                preds = logits.argmax(dim=1).cpu()
                all_preds.extend(preds.tolist())
                all_labels.extend(lbl[valid].tolist())

        acc = accuracy_score(all_labels, all_preds)
        best_acc = max(best_acc, acc)
        if (epoch + 1) % 10 == 0:
            print(f"    [Supervised frac={label_fraction:.2f}] epoch {epoch+1}/{num_epochs} | acc={acc:.4f}")

    return best_acc


# ---------------------------------------------------------------------------
# Plotting
# ---------------------------------------------------------------------------

def plot_label_efficiency(
    results: Dict[str, Dict[float, float]],
    label_fractions: List[float],
    save_path: str,
) -> None:
    """Plot label efficiency curves for all models."""
    try:
        import matplotlib.pyplot as plt

        fig, ax = plt.subplots(figsize=(8, 5))
        styles = {
            "SimCLR": {"color": "steelblue", "marker": "o", "linestyle": "-"},
            "MAE": {"color": "darkorange", "marker": "s", "linestyle": "--"},
            "Supervised": {"color": "seagreen", "marker": "^", "linestyle": "-."},
        }

        for model_name, accs in results.items():
            fracs = sorted(accs.keys())
            vals = [accs[f] for f in fracs]
            style = styles.get(model_name, {"color": "grey", "marker": "x", "linestyle": ":"})
            ax.plot([f * 100 for f in fracs], [v * 100 for v in vals],
                    label=model_name, **style, linewidth=2, markersize=8)

        ax.set_xlabel("Label fraction (%)", fontsize=12)
        ax.set_ylabel("Val Accuracy (%)", fontsize=12)
        ax.set_title("Label Efficiency: SSL Pre-training vs Supervised", fontsize=13)
        ax.set_xscale("log")
        ax.set_xticks([1, 5, 10, 100])
        ax.get_xaxis().set_major_formatter(plt.ScalarFormatter())
        ax.legend(fontsize=11)
        ax.grid(True, alpha=0.3)
        plt.tight_layout()
        fig.savefig(save_path, dpi=200, bbox_inches="tight")
        plt.close(fig)
        print(f"Saved label efficiency curve → {save_path}")
    except Exception as e:
        print(f"Plotting failed: {e}")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main(
    cfg,
    simclr_ckpt: Optional[str] = None,
    mae_ckpt: Optional[str] = None,
    run_supervised: bool = True,
    supervised_epochs: int = 50,
) -> None:
    seed_everything(cfg.project.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    output_dir = cfg.project.output_dir
    os.makedirs(output_dir, exist_ok=True)
    figures_dir = os.path.join(output_dir, "figures")
    os.makedirs(figures_dir, exist_ok=True)

    label_fractions = list(cfg.semi_supervised.label_fractions)
    aug_cfg = OmegaConf.create({"crop_size": 224, "normalize_mean": [0.485, 0.456, 0.406],
                                 "normalize_std": [0.229, 0.224, 0.225]})
    transform = get_eval_transform(aug_cfg)
    train_ds = build_dataset(cfg, split="train", transform=transform)
    val_ds = build_dataset(cfg, split="val", transform=transform)
    train_loader = DataLoader(train_ds, batch_size=256, num_workers=cfg.data.num_workers)
    val_loader = DataLoader(val_ds, batch_size=256, num_workers=cfg.data.num_workers)

    all_results: Dict[str, Dict[float, float]] = {}

    # ── SSL models ────────────────────────────────────────────────────────
    for model_name, ckpt_path, model_type in [
        ("SimCLR", simclr_ckpt, "simclr"),
        ("MAE", mae_ckpt, "mae"),
    ]:
        if ckpt_path is None:
            continue
        print(f"\n{'='*50}\nProcessing {model_name}...\n{'='*50}")

        if model_type == "simclr":
            from models.simclr import build_simclr
            m_cfg = OmegaConf.load("configs/simclr.yaml")
            model = build_simclr(m_cfg).to(device)
        else:
            from models.mae import build_mae
            m_cfg = OmegaConf.load("configs/mae.yaml")
            model = build_mae(m_cfg).to(device)

        ckpt = torch.load(ckpt_path, map_location=device)
        model.load_state_dict(ckpt["model"])

        print(f"Extracting {model_name} features...")
        train_feats, train_labels = extract_features(model, train_loader, device)
        val_feats, val_labels = extract_features(model, val_loader, device)

        all_results[model_name] = {}
        for frac in label_fractions:
            acc = ssl_linear_probe_at_fraction(
                train_feats, train_labels, val_feats, val_labels,
                label_fraction=frac, seed=cfg.project.seed,
            )
            all_results[model_name][frac] = acc
            print(f"  {model_name} frac={frac:.2f} → acc={acc:.4f}")

    # ── Supervised baseline ───────────────────────────────────────────────
    if run_supervised and cfg.semi_supervised.supervised_baseline:
        print(f"\n{'='*50}\nTraining supervised baselines...\n{'='*50}")
        all_results["Supervised"] = {}
        for frac in label_fractions:
            print(f"\nSupervised baseline: frac={frac}")
            acc = train_supervised_baseline(cfg, device, frac,
                                             num_epochs=supervised_epochs,
                                             seed=cfg.project.seed)
            all_results["Supervised"][frac] = acc
            print(f"  Supervised frac={frac:.2f} → best acc={acc:.4f}")

    # ── Plot ──────────────────────────────────────────────────────────────
    plot_path = os.path.join(figures_dir, "label_efficiency_curves.png")
    plot_label_efficiency(all_results, label_fractions, plot_path)

    # ── Save ──────────────────────────────────────────────────────────────
    out = {
        name: {str(k): v for k, v in accs.items()}
        for name, accs in all_results.items()
    }
    out_path = os.path.join(output_dir, "semi_supervised_results.json")
    with open(out_path, "w") as f:
        json.dump(out, f, indent=2)
    print(f"Saved → {out_path}")

    # ── W&B ───────────────────────────────────────────────────────────────
    try:
        import wandb
        if cfg.logging.wandb:
            wandb.init(project=cfg.project.name, name="semi_supervised", reinit=True)
            for model_name, accs in all_results.items():
                for frac, acc in accs.items():
                    wandb.log({
                        f"semi_sup/{model_name}/acc": acc,
                        "label_fraction": frac,
                    })
            wandb.log({"label_efficiency": wandb.Image(plot_path)})
            wandb.finish()
    except Exception:
        pass


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def parse_args():
    parser = argparse.ArgumentParser(description="Semi-supervised benchmark")
    parser.add_argument("--config", type=str, default="configs/eval.yaml")
    parser.add_argument("--simclr_ckpt", type=str, default=None)
    parser.add_argument("--mae_ckpt", type=str, default=None)
    parser.add_argument("--no_supervised", action="store_true",
                        help="Skip the supervised baseline (saves time)")
    parser.add_argument("--supervised_epochs", type=int, default=50)
    parser.add_argument("overrides", nargs="*")
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    cfg = OmegaConf.load(args.config)
    if args.overrides:
        cfg = OmegaConf.merge(cfg, OmegaConf.from_dotlist(args.overrides))
    main(cfg, args.simclr_ckpt, args.mae_ckpt,
         run_supervised=not args.no_supervised,
         supervised_epochs=args.supervised_epochs)
