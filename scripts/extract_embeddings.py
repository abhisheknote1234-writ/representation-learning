"""
scripts/extract_embeddings.py
------------------------------
Extract and cache embeddings for all three dataset splits (train/val/test).

Saves:
  results/embeddings/{model_type}_{split}.npy      — float32 feature arrays
  results/embeddings/{model_type}_{split}_labels.npy — int64 label arrays
  results/embeddings/{model_type}_{split}_paths.txt  — one path per line

These cached embeddings speed up downstream eval/analysis scripts
(no need to re-run the encoder for every experiment).

Usage
-----
  python scripts/extract_embeddings.py --config configs/eval.yaml \\
         --checkpoint checkpoints/simclr/best.pt \\
         --model_type simclr
"""

import os
import sys
import argparse
from pathlib import Path
from typing import List

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
from omegaconf import OmegaConf
from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from data.utils import seed_everything
from data.rod_dataset import build_dataset
from data.augmentations import get_eval_transform


# ---------------------------------------------------------------------------
# Extraction
# ---------------------------------------------------------------------------

@torch.no_grad()
def extract_and_save(
    model: torch.nn.Module,
    loader: DataLoader,
    device: torch.device,
    out_prefix: str,
    normalize: bool = False,
) -> None:
    """
    Extract features from all batches and save as .npy arrays.

    Parameters
    ----------
    out_prefix : path prefix, e.g. "results/embeddings/simclr_train"
                 Saves: out_prefix.npy, out_prefix_labels.npy, out_prefix_paths.txt
    normalize  : L2-normalise features before saving
    """
    model.eval()
    all_feats, all_labels, all_paths = [], [], []

    for batch in tqdm(loader, desc=f"Extracting → {Path(out_prefix).name}"):
        imgs = batch["image"].to(device, non_blocking=True)
        with torch.cuda.amp.autocast(enabled=True):
            feats = model.encode(imgs)
        if normalize:
            feats = F.normalize(feats, dim=-1)
        all_feats.append(feats.cpu().float().numpy())
        all_labels.append(batch["label"].numpy())
        all_paths.extend(batch["img_path"])

    feats_np = np.concatenate(all_feats, axis=0).astype(np.float32)
    labels_np = np.concatenate(all_labels, axis=0).astype(np.int64)

    os.makedirs(Path(out_prefix).parent, exist_ok=True)
    np.save(f"{out_prefix}.npy", feats_np)
    np.save(f"{out_prefix}_labels.npy", labels_np)
    with open(f"{out_prefix}_paths.txt", "w") as f:
        f.write("\n".join(all_paths))

    print(f"  Saved {feats_np.shape} features → {out_prefix}.npy")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main(cfg, checkpoint_path: str, model_type: str) -> None:
    seed_everything(cfg.project.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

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
    print(f"Loaded checkpoint: {checkpoint_path}")

    # ── Transform ─────────────────────────────────────────────────────────
    aug_cfg = OmegaConf.create({
        "crop_size": 224,
        "normalize_mean": [0.485, 0.456, 0.406],
        "normalize_std": [0.229, 0.224, 0.225],
    })
    transform = get_eval_transform(aug_cfg)
    emb_dir = os.path.join(cfg.project.output_dir, "embeddings")

    # ── Extract for each split ────────────────────────────────────────────
    for split in ["train", "val", "test"]:
        print(f"\nProcessing {split} split...")
        ds = build_dataset(cfg, split=split, transform=transform)
        loader = DataLoader(
            ds,
            batch_size=256,
            shuffle=False,
            num_workers=cfg.data.num_workers,
            pin_memory=cfg.data.pin_memory,
        )
        out_prefix = os.path.join(emb_dir, f"{model_type}_{split}")
        extract_and_save(model, loader, device, out_prefix, normalize=True)

    print("\nEmbedding extraction complete.")
    print(f"Files saved in: {emb_dir}/")


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def parse_args():
    parser = argparse.ArgumentParser(description="Extract and cache SSL embeddings")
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
