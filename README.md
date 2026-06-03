# SSL-ROD: Self-Supervised Representation Learning on the ROD Dataset

A complete, reproducible research pipeline comparing **SimCLR** and **Masked Autoencoders (MAE)** on the ROD (Real-Time Obstacle Detection) dataset — 24,326 images across 25 urban obstacle classes.

---

## Table of Contents

1. [Overview](#overview)
2. [Project Structure](#project-structure)
3. [Installation](#installation)
4. [Dataset Setup](#dataset-setup)
5. [Quickstart](#quickstart)
6. [Training](#training)
7. [Evaluation](#evaluation)
8. [Analysis & Visualisation](#analysis--visualisation)
9. [Ablation Studies](#ablation-studies)
10. [Hybrid Objective Experiment](#hybrid-objective-experiment)
11. [Expected Results](#expected-results)
12. [Configuration Reference](#configuration-reference)
13. [Reproducibility Notes](#reproducibility-notes)

---

## Overview

| Feature | SimCLR | MAE |
|---|---|---|
| Backbone | ResNet-50 | ViT-Base/16 |
| Pre-training objective | Contrastive (NT-Xent) | Reconstruction (MSE) |
| Batch size | 256 | 64 |
| Epochs | 200 | 400 |
| Warmup | 10 epochs | 40 epochs |
| Optimizer | AdamW (lr=3e-4) | AdamW (lr=1.5e-4) |
| Masking strategy | N/A | Random (75%) or BBox-guided |

**Evaluation suite:**
- Linear probe at 1%, 5%, 10%, 100% label fractions
- k-NN evaluation (k=5, 20, 50)
- k-Means clustering (NMI, ARI, Purity)
- Image retrieval with FAISS (Recall@1/5/10, mAP)
- Geometry metrics (alignment, uniformity, participation ratio)
- Layer-wise probing (MAE ViT blocks 3, 6, 9, 12)
- CKA cross-model similarity

---

## Project Structure

```
ssl-rod/
├── configs/
│   ├── simclr.yaml          # SimCLR hyperparameters
│   ├── mae.yaml             # MAE hyperparameters
│   ├── hybrid.yaml          # HybridSSL hyperparameters
│   └── eval.yaml            # Evaluation configuration
├── data/
│   ├── rod_dataset.py       # WholeImageDataset + CroppedBoxDataset
│   ├── augmentations.py     # SimCLR, MAE, Hybrid transforms
│   └── utils.py             # YOLO parser, patch converter, seeding
├── models/
│   ├── simclr.py            # ResNet-50 + projection head
│   ├── mae.py               # ViT encoder + MAE decoder + masking
│   ├── hybrid.py            # HybridSSL (shared ViT-Small)
│   └── backbones.py         # ResNet50Backbone, ViTEncoder
├── losses/
│   ├── nt_xent.py           # NT-Xent loss + alignment/uniformity
│   └── mae_loss.py          # MAE MSE reconstruction loss
├── train/
│   ├── train_simclr.py      # SimCLR training loop
│   ├── train_mae.py         # MAE training loop
│   └── train_hybrid.py      # HybridSSL + lambda sweep
├── eval/
│   ├── linear_probe.py      # Frozen linear probe
│   ├── knn_eval.py          # Cosine k-NN evaluation
│   ├── clustering.py        # k-Means (NMI, ARI, Purity)
│   ├── retrieval.py         # FAISS Recall@K + mAP
│   ├── geometry.py          # Alignment, uniformity, PR, dead dims
│   └── layer_probe.py       # Layer-wise ViT probing
├── analysis/
│   ├── umap_viz.py          # UMAP 4-panel comparison
│   ├── similarity_heatmap.py # 25×25 class cosine similarity
│   ├── retrieval_grid.py    # Top-5 retrieval visualisation
│   ├── mae_reconstruction.py # 25-row reconstruction grid
│   ├── cka.py               # CKA cross-model analysis
│   └── longtail_analysis.py # Long-tail scatter + regression
├── ablations/
│   ├── run_simclr_ablations.py
│   └── run_mae_ablations.py
├── scripts/
│   ├── extract_embeddings.py
│   ├── run_all_eval.sh
│   └── download_data.sh
├── requirements.txt
├── environment.yaml
└── README.md
```

---

## Installation

### Option A — Conda (recommended)

```bash
conda env create -f environment.yaml
conda activate ssl-rod
```

### Option B — pip

```bash
python -m venv ssl-rod-env
source ssl-rod-env/bin/activate
pip install -r requirements.txt
```

### Verify installation

```bash
python -c "import torch; print(torch.__version__, torch.cuda.is_available())"
python -c "import timm, faiss, umap, wandb; print('All dependencies OK')"
```

---

## Dataset Setup

```bash
chmod +x scripts/download_data.sh
./scripts/download_data.sh --data_dir data/ROD
```

Then place the ROD dataset at `data/ROD/` following this layout:

```
data/ROD/
├── images/
│   ├── train/    (19,186 images)
│   ├── val/      (3,511 images)
│   └── test/     (1,629 images)
├── labels/
│   ├── train/    (matching YOLO .txt files)
│   ├── val/
│   └── test/
└── data.yaml
```

Each YOLO label file contains one line per bounding box:
```
class_id  cx  cy  width  height   (all normalised 0–1)
```

---

## Quickstart

### Train SimCLR (200 epochs)

```bash
python train/train_simclr.py --config configs/simclr.yaml
```

### Train MAE (400 epochs)

```bash
python train/train_mae.py --config configs/mae.yaml
```

### Run full evaluation suite

```bash
chmod +x scripts/run_all_eval.sh
./scripts/run_all_eval.sh \
    --simclr_ckpt checkpoints/simclr/best.pt \
    --mae_ckpt    checkpoints/mae/best.pt
```

---

## Training

All training scripts accept:
- `--config` — path to YAML config
- Positional OmegaConf overrides: `key=value`

### SimCLR

```bash
# Standard run
python train/train_simclr.py --config configs/simclr.yaml

# Override batch size and temperature
python train/train_simclr.py --config configs/simclr.yaml \
    training.batch_size=128 loss.temperature=0.1

# Resume from checkpoint
python train/train_simclr.py --config configs/simclr.yaml --resume
```

### MAE with BBox-Guided Masking

```bash
python train/train_mae.py --config configs/mae.yaml \
    model.mask_strategy=bbox_guided
```

### HybridSSL

```bash
# Single lambda
python train/train_hybrid.py --config configs/hybrid.yaml \
    model.lambda_reconstruction=0.5

# Lambda sweep (trains 5 separate models)
python train/train_hybrid.py --config configs/hybrid.yaml --sweep_lambda
```

### GPU memory tips

For GPUs with < 16 GB VRAM:

```yaml
# In configs/simclr.yaml:
training:
  batch_size: 64
  grad_accumulation_steps: 4  # effective batch = 256
```

---

## Evaluation

All eval scripts share the same CLI pattern:

```bash
python eval/<script>.py \
    --config configs/eval.yaml \
    --checkpoint checkpoints/<model>/best.pt \
    --model_type <simclr|mae|hybrid>
```

### Individual evaluations

```bash
# Linear probe
python eval/linear_probe.py --config configs/eval.yaml \
    --checkpoint checkpoints/simclr/best.pt --model_type simclr

# k-NN
python eval/knn_eval.py --config configs/eval.yaml \
    --checkpoint checkpoints/mae/best.pt --model_type mae

# Clustering
python eval/clustering.py --config configs/eval.yaml \
    --checkpoint checkpoints/simclr/best.pt --model_type simclr

# Retrieval
python eval/retrieval.py --config configs/eval.yaml \
    --checkpoint checkpoints/simclr/best.pt --model_type simclr

# Geometry metrics
python eval/geometry.py --config configs/eval.yaml \
    --checkpoint checkpoints/simclr/best.pt --model_type simclr

# Layer-wise probing (MAE only)
python eval/layer_probe.py --config configs/eval.yaml \
    --checkpoint checkpoints/mae/best.pt
```

### Embedding cache (recommended for faster re-evaluation)

```bash
python scripts/extract_embeddings.py \
    --config configs/eval.yaml \
    --checkpoint checkpoints/simclr/best.pt \
    --model_type simclr
```

---

## Analysis & Visualisation

```bash
# UMAP 4-panel comparison
python analysis/umap_viz.py \
    --simclr_ckpt checkpoints/simclr/best.pt \
    --mae_ckpt    checkpoints/mae/best.pt

# Class similarity heatmaps (SimCLR vs MAE)
python analysis/similarity_heatmap.py \
    --simclr_ckpt checkpoints/simclr/best.pt \
    --mae_ckpt    checkpoints/mae/best.pt

# Retrieval grid
python analysis/retrieval_grid.py \
    --checkpoint checkpoints/simclr/best.pt --model_type simclr

# MAE reconstruction grid (25 rows)
python analysis/mae_reconstruction.py \
    --checkpoint checkpoints/mae/best.pt

# CKA analysis
python analysis/cka.py \
    --simclr_ckpt checkpoints/simclr/best.pt \
    --mae_ckpt    checkpoints/mae/best.pt

# Long-tail analysis
python analysis/longtail_analysis.py \
    --results_dir results --model_type simclr
```

All figures are saved to `results/figures/` at 200–300 DPI.

---

## Ablation Studies

```bash
# SimCLR ablations (temperature, crop scale, proj depth, batch size)
python ablations/run_simclr_ablations.py \
    --config configs/simclr.yaml \
    --ablation_epochs 50

# MAE ablations (mask ratio, strategy, decoder depth, patch size)
python ablations/run_mae_ablations.py \
    --config configs/mae.yaml \
    --ablation_epochs 100
```

Results are saved to `results/ablations/` as JSON files and logged to W&B.

---

## Hybrid Objective Experiment

```bash
# Run lambda sweep [0.0, 0.25, 0.5, 0.75, 1.0]
python train/train_hybrid.py --config configs/hybrid.yaml --sweep_lambda
```

λ=0 → pure SimCLR; λ=1 → pure MAE reconstruction.
The kNN accuracy vs λ curve is logged to W&B.

---

## Expected Results

> Results are indicative targets based on published benchmarks.
> Actual numbers depend on GPU, data quality, and random seed.

### Linear Probe Accuracy (val set, full labels)

| Model | Top-1 Acc |
|---|---|
| SimCLR (ResNet-50, 200ep) | ~55–65% |
| MAE (ViT-B/16, 400ep) | ~60–70% |
| Supervised ResNet-50 | ~70–78% |

### k-NN Accuracy (k=5, val set)

| Model | k=5 | k=20 | k=50 |
|---|---|---|---|
| SimCLR | ~48–58% | ~50–60% | ~51–61% |
| MAE | ~52–62% | ~54–64% | ~55–65% |

### Clustering (val set)

| Model | NMI | ARI | Purity |
|---|---|---|---|
| SimCLR | ~0.45–0.55 | ~0.25–0.35 | ~0.40–0.50 |
| MAE | ~0.50–0.60 | ~0.30–0.40 | ~0.45–0.55 |

### Image Retrieval (test set)

| Model | Recall@1 | Recall@5 | mAP |
|---|---|---|---|
| SimCLR | ~45–55% | ~65–75% | ~0.40–0.50 |
| MAE | ~50–60% | ~68–78% | ~0.44–0.54 |

### Geometry Metrics

| Model | Alignment↓ | Uniformity↑ | Participation Ratio |
|---|---|---|---|
| SimCLR | ~0.05–0.15 | ~-3 to -4 | ~50–100 |
| MAE | N/A | ~-2 to -3 | ~100–200 |

### Label Efficiency (10% labels)

| Model | 1% | 5% | 10% | 100% |
|---|---|---|---|---|
| SimCLR | ~25% | ~40% | ~50% | ~62% |
| MAE | ~28% | ~44% | ~54% | ~66% |
| Supervised | ~15% | ~30% | ~45% | ~75% |

---

## Configuration Reference

All hyperparameters live in `configs/*.yaml`. Override from the CLI:

```bash
python train/train_simclr.py --config configs/simclr.yaml \
    training.lr=1e-3 \
    loss.temperature=0.05 \
    model.proj_head_depth=3
```

Key config sections:

| Section | Key parameters |
|---|---|
| `project` | name, run_name, seed, checkpoint_dir |
| `data` | root, img_size, num_workers, dataset_mode |
| `model` | backbone, projection dims, mask_ratio |
| `augmentation` | crop_size, scale, jitter params |
| `loss` | temperature (SimCLR), normalize_targets (MAE) |
| `training` | epochs, batch_size, lr, weight_decay, warmup_epochs |
| `logging` | wandb, log_every |

---

## Reproducibility Notes

- All scripts call `seed_everything(cfg.project.seed)` at entry
- Default seed: **42**
- `torch.backends.cudnn.deterministic = True`
- Checkpoint format includes the full config dict for exact reproduction
- To reproduce a run: `python train/train_simclr.py --config checkpoints/simclr/best.pt::cfg`
- Mixed precision (AMP) is enabled by default; disable with `training.mixed_precision=false`

### Exact reproduction command

```bash
python train/train_simclr.py \
    --config configs/simclr.yaml \
    project.seed=42 \
    training.batch_size=256 \
    training.epochs=200 \
    loss.temperature=0.07
```

---

## W&B Integration

All runs are logged to the `ssl-rod-comparison` W&B project.

```bash
wandb login   # one-time setup
python train/train_simclr.py --config configs/simclr.yaml
# → logged at wandb.ai/YOUR_USER/ssl-rod-comparison
```

Disable W&B: `logging.wandb=false`

---

## Citation

If you use this codebase, please cite the original methods:

```bibtex
@inproceedings{chen2020simclr,
  title={A Simple Framework for Contrastive Learning},
  author={Chen, Ting and Kornblith, Simon and Norouzi, Mohammad and Hinton, Geoffrey},
  booktitle={ICML}, year={2020}
}

@inproceedings{he2022mae,
  title={Masked Autoencoders Are Scalable Vision Learners},
  author={He, Kaiming and Chen, Xinlei and Xie, Saining and Li, Yanghao and Doll{\'a}r, Piotr and Girshick, Ross},
  booktitle={CVPR}, year={2022}
}
```
