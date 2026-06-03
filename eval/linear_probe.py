"""
eval/linear_probe.py
--------------------
Linear probe evaluation on frozen SSL representations.

- Extract features from the full validation set
- Train sklearn LogisticRegression (frozen encoder)
- Report top-1 accuracy overall and per class
- Run at label fractions: [0.01, 0.05, 0.10, 1.0]

Usage
-----
  python eval/linear_probe.py --config configs/eval.yaml \\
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
from torch.utils.data import DataLoader
from omegaconf import OmegaConf
from tqdm import tqdm
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, classification_report

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from data.utils import seed_everything
from data.rod_dataset import build_dataset, ROD_CLASSES
from data.augmentations import get_eval_transform


# ---------------------------------------------------------------------------
# Feature extraction
# ---------------------------------------------------------------------------

@torch.no_grad()
def extract_features(
    model: torch.nn.Module,
    loader: DataLoader,
    device: torch.device,
    use_amp: bool = True,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Run the encoder on all batches, collect feature vectors and labels.

    Returns
    -------
    features : (N, D) float32
    labels   : (N,) int64
    """
    model.eval()
    all_feats, all_labels = [], []
    for batch in tqdm(loader, desc="Extracting features", leave=False):
        imgs = batch["image"].to(device, non_blocking=True)
        labels = batch["label"]
        use_amp_cuda = use_amp and device.type == "cuda"
        with torch.cuda.amp.autocast(enabled=use_amp_cuda):
            feats = model.encode(imgs)
        all_feats.append(feats.cpu().float().numpy())
        all_labels.append(labels.numpy())
    features = np.concatenate(all_feats, axis=0)
    labels = np.concatenate(all_labels, axis=0)
    return features, labels


# ---------------------------------------------------------------------------
# Linear probe at a specific label fraction
# ---------------------------------------------------------------------------

def run_linear_probe(
    train_feats: np.ndarray,
    train_labels: np.ndarray,
    val_feats: np.ndarray,
    val_labels: np.ndarray,
    label_fraction: float,
    cfg_eval,
    seed: int = 42,
) -> Dict:
    """
    Sub-sample train_feats by label_fraction (stratified), train LR, evaluate.

    Returns a metrics dict.
    """
    from sklearn.utils import resample

    # Remove samples with label == -1 (unannotated images)
    valid_train = train_labels != -1
    valid_val = val_labels != -1
    train_feats = train_feats[valid_train]
    train_labels = train_labels[valid_train]
    val_feats = val_feats[valid_val]
    val_labels = val_labels[valid_val]

    # Stratified subsample of train set
    if label_fraction < 1.0:
        rng = np.random.RandomState(seed)
        indices = []
        for cls in np.unique(train_labels):
            cls_idx = np.where(train_labels == cls)[0]
            n_keep = max(1, int(len(cls_idx) * label_fraction))
            chosen = rng.choice(cls_idx, n_keep, replace=False)
            indices.extend(chosen.tolist())
        indices = np.array(indices)
        X_train = train_feats[indices]
        y_train = train_labels[indices]
    else:
        X_train = train_feats
        y_train = train_labels

    # Normalise features
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_val_scaled = scaler.transform(val_feats)

    y_train_clean = y_train
    y_val_clean = val_labels

    clf = LogisticRegression(
        max_iter=cfg_eval.linear_probe.max_iter,
        C=cfg_eval.linear_probe.C,
        solver="lbfgs",
        n_jobs=-1,
        random_state=seed,
    )
    clf.fit(X_train_scaled, y_train_clean)
    preds = clf.predict(X_val_scaled)

    overall_acc = accuracy_score(y_val_clean, preds)
    report = classification_report(
        y_val_clean, preds,
        labels=list(range(len(ROD_CLASSES))),
        target_names=ROD_CLASSES,
        output_dict=True,
        zero_division=0,
    )
    per_class_acc = {cls: report[cls]["recall"] for cls in ROD_CLASSES if cls in report}

    return {
        "label_fraction": label_fraction,
        "n_train_samples": int(X_train_scaled.shape[0]),
        "overall_accuracy": float(overall_acc),
        "per_class_accuracy": per_class_acc,
    }


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main(cfg, checkpoint_path: str, model_type: str) -> None:
    seed_everything(cfg.project.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    os.makedirs(cfg.project.output_dir, exist_ok=True)

    # ── Load model ────────────────────────────────────────────────────────
    if model_type == "simclr":
        from models.simclr import build_simclr
        from omegaconf import OmegaConf as OC
        simclr_cfg = OC.load("configs/simclr.yaml")
        model = build_simclr(simclr_cfg).to(device)
    elif model_type == "mae":
        from models.mae import build_mae
        from omegaconf import OmegaConf as OC
        mae_cfg = OC.load("configs/mae.yaml")
        model = build_mae(mae_cfg).to(device)
    elif model_type == "hybrid":
        from models.hybrid import build_hybrid
        from omegaconf import OmegaConf as OC
        hybrid_cfg = OC.load("configs/hybrid.yaml")
        model = build_hybrid(hybrid_cfg).to(device)
    else:
        raise ValueError(f"Unknown model_type: {model_type}")

    ckpt = torch.load(checkpoint_path, map_location=device)
    model.load_state_dict(ckpt["model"])
    model.eval()
    print(f"Loaded checkpoint: {checkpoint_path}")

    # ── Build datasets ────────────────────────────────────────────────────
    transform = get_eval_transform(
        OmegaConf.create({"crop_size": 224, "normalize_mean": [0.485, 0.456, 0.406],
                          "normalize_std": [0.229, 0.224, 0.225]})
    )
    train_dataset = build_dataset(cfg, split="train", transform=transform)
    val_dataset = build_dataset(cfg, split="val", transform=transform)

    train_loader = DataLoader(train_dataset, batch_size=256, num_workers=cfg.data.num_workers)
    val_loader = DataLoader(val_dataset, batch_size=256, num_workers=cfg.data.num_workers)

    # ── Extract features ──────────────────────────────────────────────────
    print("Extracting train features...")
    train_feats, train_labels = extract_features(model, train_loader, device)
    print("Extracting val features...")
    val_feats, val_labels = extract_features(model, val_loader, device)
    print(f"Train: {train_feats.shape}, Val: {val_feats.shape}")

    # ── Run probes at each label fraction ─────────────────────────────────
    all_results = []
    for frac in cfg.linear_probe.label_fractions:
        print(f"\nRunning linear probe at label_fraction={frac}...")
        result = run_linear_probe(
            train_feats, train_labels,
            val_feats, val_labels,
            label_fraction=frac,
            cfg_eval=cfg,
            seed=cfg.project.seed,
        )
        all_results.append(result)
        print(
            f"  fraction={frac:.2f} | n_train={result['n_train_samples']} | "
            f"acc={result['overall_accuracy']:.4f}"
        )

    # ── Save results ──────────────────────────────────────────────────────
    out_path = os.path.join(cfg.project.output_dir, f"linear_probe_{model_type}.json")
    with open(out_path, "w") as f:
        json.dump(all_results, f, indent=2)
    print(f"\nSaved results → {out_path}")

    # ── W&B logging ───────────────────────────────────────────────────────
    try:
        import wandb
        if cfg.logging.wandb:
            wandb.init(project=cfg.project.name, name=f"linear_probe_{model_type}", reinit=True)
            for r in all_results:
                wandb.log({
                    f"linear_probe/{model_type}/acc_at_{r['label_fraction']}": r["overall_accuracy"],
                    "label_fraction": r["label_fraction"],
                })
            wandb.finish()
    except Exception:
        pass

    return all_results


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def parse_args():
    parser = argparse.ArgumentParser(description="Linear probe evaluation")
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
