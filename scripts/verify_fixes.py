"""
Quick smoke-test to verify all bug fixes compile and run correctly.
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import torch
import numpy as np
from omegaconf import OmegaConf

print("=" * 60)
print("VERIFICATION: Importing all modified modules...")
print("=" * 60)

# 1. rod_dataset.py — ROD_CLASSES order + _subsample_indices
from data.rod_dataset import ROD_CLASSES, _subsample_indices, NUM_CLASSES
assert ROD_CLASSES[0] == "Bike", f"Expected 'Bike' at index 0, got '{ROD_CLASSES[0]}'"
assert ROD_CLASSES[2] == "Car", f"Expected 'Car' at index 2, got '{ROD_CLASSES[2]}'"
assert ROD_CLASSES[24] == "Bicycle Rack", f"Expected 'Bicycle Rack' at index 24, got '{ROD_CLASSES[24]}'"
assert len(ROD_CLASSES) == 25
print("[PASS] ROD_CLASSES order matches data.yaml (25 classes)")

# Test _subsample_indices ignores label=-1
indices = list(range(10))
labels = [0, 1, 2, -1, -1, 0, 1, 2, -1, 0]
sampled = _subsample_indices(indices, labels, fraction=0.5, seed=42)
sampled_labels = [labels[i] for i in sampled]
assert -1 not in sampled_labels, f"label=-1 should not be in subsampled indices, got labels: {sampled_labels}"
print("[PASS] _subsample_indices excludes label=-1")

# 2. Models — encode() restores training mode
from models.simclr import build_simclr
from models.mae import build_mae
from models.hybrid import build_hybrid

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

simclr_cfg = OmegaConf.load("configs/simclr.yaml")
simclr_model = build_simclr(simclr_cfg).to(device)
simclr_model.train()
assert simclr_model.training, "Model should be in training mode"
with torch.no_grad():
    dummy = torch.randn(2, 3, 224, 224, device=device)
    _ = simclr_model.encode(dummy)
assert simclr_model.training, "SimCLR model should restore training mode after encode()"
print("[PASS] SimCLR encode() restores training mode")

mae_cfg = OmegaConf.load("configs/mae.yaml")
mae_model = build_mae(mae_cfg).to(device)
mae_model.train()
with torch.no_grad():
    _ = mae_model.encode(dummy)
assert mae_model.training, "MAE model should restore training mode after encode()"
print("[PASS] MAE encode() restores training mode")

hybrid_cfg = OmegaConf.load("configs/hybrid.yaml")
hybrid_model = build_hybrid(hybrid_cfg).to(device)
hybrid_model.train()
with torch.no_grad():
    _ = hybrid_model.encode(dummy)
assert hybrid_model.training, "Hybrid model should restore training mode after encode()"
print("[PASS] Hybrid encode() restores training mode")

# 3. linear_probe — filter before scale
from eval.linear_probe import run_linear_probe
eval_cfg = OmegaConf.load("configs/eval.yaml")
# Create fake features with some label=-1
fake_train_feats = np.random.randn(50, 128).astype(np.float32)
fake_train_labels = np.array([i % 5 for i in range(45)] + [-1]*5)
fake_val_feats = np.random.randn(20, 128).astype(np.float32)
fake_val_labels = np.array([i % 5 for i in range(18)] + [-1]*2)
result = run_linear_probe(fake_train_feats, fake_train_labels,
                          fake_val_feats, fake_val_labels,
                          label_fraction=1.0, cfg_eval=eval_cfg, seed=42)
assert result["n_train_samples"] == 45, f"Expected 45 train samples (excluding -1), got {result['n_train_samples']}"
print(f"[PASS] linear_probe filters -1 before scaling (n_train={result['n_train_samples']})")

# 4. clustering — per-class purity formula
from eval.clustering import cluster_purity
labels_true = np.array([0, 0, 0, 1, 1, 1])
labels_pred = np.array([0, 0, 1, 1, 1, 1])
p = cluster_purity(labels_true, labels_pred)
assert 0 < p <= 1.0, f"Purity out of range: {p}"
print(f"[PASS] cluster_purity returns valid value ({p:.2f})")

# 5. CKA — seeded subsampling
from analysis.cka import linear_cka
X = np.random.randn(100, 32)
Y = np.random.randn(100, 64)
cka1 = linear_cka(X, Y)
cka2 = linear_cka(X, Y)
assert abs(cka1 - cka2) < 1e-10, f"CKA not deterministic: {cka1} vs {cka2}"
print(f"[PASS] CKA is deterministic with seeded subsampling ({cka1:.4f})")

# 6. retrieval — n_search = max(k) not max(k)+1
# Just import to verify syntax
from eval.retrieval import run_retrieval
print("[PASS] retrieval.py imports successfully")

# 7. knn — no clamp
from eval.knn_eval import knn_predict
print("[PASS] knn_eval.py imports successfully")

# 8. geometry — imports with normalized features
from eval.geometry import extract_features_dual, compute_participation_ratio
print("[PASS] geometry.py imports successfully (extract_features_dual)")

# 9. ablations — warmup scaling
from ablations.run_simclr_ablations import run_ablation as simclr_abl
from ablations.run_mae_ablations import run_ablation as mae_abl
print("[PASS] ablation scripts import successfully")

print()
print("=" * 60)
print("ALL VERIFICATION CHECKS PASSED!")
print("=" * 60)
