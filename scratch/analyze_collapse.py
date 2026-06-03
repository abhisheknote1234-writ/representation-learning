import torch
import numpy as np
import sys
from pathlib import Path

# Add project root to path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from models.simclr import build_simclr
from data.rod_dataset import build_dataset
from data.augmentations import get_eval_transform
from torch.utils.data import DataLoader
from omegaconf import OmegaConf

def run():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    cfg = OmegaConf.load("configs/eval.yaml")
    simclr_cfg = OmegaConf.load("configs/simclr.yaml")

    # Load model
    model = build_simclr(simclr_cfg).to(device)
    ckpt = torch.load("checkpoints/simclr/epoch_0200.pt", map_location=device)
    model.load_state_dict(ckpt["model"])
    model.eval()

    # Load data
    aug_cfg = OmegaConf.create({"crop_size": 224, "normalize_mean": [0.485, 0.456, 0.406],
                                 "normalize_std": [0.229, 0.224, 0.225]})
    eval_transform = get_eval_transform(aug_cfg)
    val_ds = build_dataset(cfg, split="val", transform=eval_transform)
    val_loader = DataLoader(val_ds, batch_size=256, num_workers=cfg.data.num_workers)

    # Extract features
    all_raw_feats = []
    all_norm_feats = []
    with torch.no_grad():
        for batch in val_loader:
            imgs = batch["image"].to(device)
            feats = model.encode(imgs)
            all_raw_feats.append(feats.cpu().numpy())
            feats_norm = torch.nn.functional.normalize(feats, dim=-1)
            all_norm_feats.append(feats_norm.cpu().numpy())

    raw_feats = np.concatenate(all_raw_feats, axis=0)
    norm_feats = np.concatenate(all_norm_feats, axis=0)

    print(f"Raw Features Stats:")
    print(f"  Shape: {raw_feats.shape}")
    print(f"  Mean of variance per dim: {raw_feats.var(axis=0).mean():.6f}")
    print(f"  Max variance per dim: {raw_feats.var(axis=0).max():.6f}")
    print(f"  Min variance per dim: {raw_feats.var(axis=0).min():.6f}")
    print(f"  Average L2 norm of raw features: {np.linalg.norm(raw_feats, axis=1).mean():.4f}")

    print(f"\nNormalized Features Stats:")
    print(f"  Shape: {norm_feats.shape}")
    print(f"  Mean of variance per dim: {norm_feats.var(axis=0).mean():.6f}")
    print(f"  Max variance per dim: {norm_feats.var(axis=0).max():.6f}")
    print(f"  Min variance per dim: {norm_feats.var(axis=0).min():.6f}")
    print(f"  Sum of variances: {norm_feats.var(axis=0).sum():.4f}")

    # Check variance distribution
    variances = norm_feats.var(axis=0)
    print(f"  Num dimensions with variance > 0.01: {(variances > 0.01).sum()}")
    print(f"  Num dimensions with variance > 0.001: {(variances > 0.001).sum()}")
    print(f"  Num dimensions with variance > 0.0001: {(variances > 0.0001).sum()}")
    print(f"  Num dimensions with variance > 0.00001: {(variances > 0.00001).sum()}")

    # SVD for participation ratio
    feats_centred = norm_feats - norm_feats.mean(axis=0, keepdims=True)
    U, s, Vt = np.linalg.svd(feats_centred, full_matrices=False)
    eigenvalues = s ** 2
    pr = (eigenvalues.sum() ** 2) / (eigenvalues ** 2).sum()
    print(f"\nParticipation Ratio: {pr:.2f}")

if __name__ == '__main__':
    run()
