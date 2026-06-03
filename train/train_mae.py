"""
train/train_mae.py
------------------
MAE pre-training script.

Key differences from SimCLR training:
  - Single view per image (no contrastive pairs)
  - 400 epochs, batch size 64, 40-epoch linear warm-up
  - Log reconstruction grid (masked | reconstruction | original) to W&B
    every 10 epochs for 8 sample images
  - Supports bbox_guided masking (loads YOLO boxes per batch)

Usage
-----
  python train/train_mae.py --config configs/mae.yaml
  python train/train_mae.py --config configs/mae.yaml mask_strategy=bbox_guided
"""

import os
import sys
import time
import argparse
import math
from pathlib import Path
from typing import Optional, List

import torch
import torch.nn as nn
from torch.cuda.amp import GradScaler, autocast
from torch.utils.data import DataLoader
from omegaconf import OmegaConf
from tqdm import tqdm
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from data.utils import seed_everything, parse_yolo_annotation, img_path_to_label_path
from data.rod_dataset import build_dataset
from data.augmentations import MAEAugmentation
from models.mae import build_mae
from losses.mae_loss import MAELoss, masked_fraction

try:
    import wandb
    WANDB_AVAILABLE = True
except ImportError:
    WANDB_AVAILABLE = False

try:
    import matplotlib.pyplot as plt
    MPL_AVAILABLE = True
except ImportError:
    MPL_AVAILABLE = False


# ---------------------------------------------------------------------------
# LR schedule
# ---------------------------------------------------------------------------

def get_lr(epoch: int, base_lr: float, warmup_epochs: int, total_epochs: int) -> float:
    if epoch < warmup_epochs:
        return base_lr * (epoch + 1) / warmup_epochs
    progress = (epoch - warmup_epochs) / max(1, total_epochs - warmup_epochs)
    return base_lr * 0.5 * (1 + math.cos(math.pi * progress))


# ---------------------------------------------------------------------------
# Checkpoint helpers
# ---------------------------------------------------------------------------

def save_checkpoint(state, ckpt_dir, epoch, is_best=False):
    os.makedirs(ckpt_dir, exist_ok=True)
    path = os.path.join(ckpt_dir, f"epoch_{epoch:04d}.pt")
    torch.save(state, path)
    if is_best:
        torch.save(state, os.path.join(ckpt_dir, "best.pt"))
    print(f"  [ckpt] saved → {path}")


def load_checkpoint(ckpt_path, model, optimizer, scaler):
    ckpt = torch.load(ckpt_path, map_location="cpu")
    model.load_state_dict(ckpt["model"])
    optimizer.load_state_dict(ckpt["optimizer"])
    scaler.load_state_dict(ckpt["scaler"])
    print(f"  [ckpt] resumed from epoch {ckpt['epoch']} ({ckpt_path})")
    return ckpt["epoch"] + 1


def find_latest_checkpoint(ckpt_dir):
    ckpt_dir = Path(ckpt_dir)
    if not ckpt_dir.exists():
        return None
    files = sorted(ckpt_dir.glob("epoch_*.pt"))
    return str(files[-1]) if files else None


# ---------------------------------------------------------------------------
# YOLO box loader (for bbox_guided masking)
# ---------------------------------------------------------------------------

def load_yolo_boxes_for_batch(img_paths: List[str], img_size: int = 224):
    """
    Load the first YOLO bounding box for each image in the batch.

    Returns
    -------
    list of (cx, cy, w, h) normalised tuples, or None if no annotation.
    """
    boxes = []
    for p in img_paths:
        label_path = img_path_to_label_path(p)
        if not os.path.exists(label_path):
            boxes.append(None)
            continue
        annots = parse_yolo_annotation(label_path, img_size, img_size)
        if not annots:
            boxes.append(None)
            continue
        # Convert absolute pixels back to normalised (cx, cy, w, h)
        cls_id, x1, y1, x2, y2 = annots[0]
        cx = ((x1 + x2) / 2) / img_size
        cy = ((y1 + y2) / 2) / img_size
        bw = (x2 - x1) / img_size
        bh = (y2 - y1) / img_size
        boxes.append((cx, cy, bw, bh))
    return boxes


# ---------------------------------------------------------------------------
# Reconstruction grid visualisation
# ---------------------------------------------------------------------------

def make_reconstruction_grid(
    masked_input: torch.Tensor,
    recon: torch.Tensor,
    original: torch.Tensor,
    n_samples: int = 8,
    mean=(0.485, 0.456, 0.406),
    std=(0.229, 0.224, 0.225),
) -> Optional["wandb.Image"]:
    """
    Build a W&B Image showing [masked | reconstruction | original] side by side.
    """
    if not MPL_AVAILABLE or not WANDB_AVAILABLE:
        return None

    def unnorm(t):
        """Unnormalise tensor (C, H, W) → numpy (H, W, 3) in [0, 1]."""
        m = torch.tensor(mean, device=t.device).view(3, 1, 1)
        s = torch.tensor(std, device=t.device).view(3, 1, 1)
        t = t * s + m
        return t.clamp(0, 1).permute(1, 2, 0).cpu().numpy()

    n = min(n_samples, masked_input.shape[0])
    fig, axes = plt.subplots(n, 3, figsize=(9, n * 3))
    if n == 1:
        axes = axes[None, :]

    for i in range(n):
        axes[i, 0].imshow(unnorm(masked_input[i]))
        axes[i, 0].set_title("Masked Input", fontsize=7)
        axes[i, 1].imshow(unnorm(recon[i]))
        axes[i, 1].set_title("Reconstruction", fontsize=7)
        axes[i, 2].imshow(unnorm(original[i]))
        axes[i, 2].set_title("Original", fontsize=7)
        for ax in axes[i]:
            ax.axis("off")

    plt.tight_layout()
    wb_img = wandb.Image(fig)
    plt.close(fig)
    return wb_img


# ---------------------------------------------------------------------------
# Main training function
# ---------------------------------------------------------------------------

def train(cfg) -> None:
    seed_everything(cfg.project.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    os.makedirs(cfg.project.checkpoint_dir, exist_ok=True)
    os.makedirs(cfg.project.output_dir, exist_ok=True)

    if cfg.logging.wandb and WANDB_AVAILABLE:
        wandb.init(
            project=cfg.project.name,
            name=cfg.project.run_name,
            config=OmegaConf.to_container(cfg, resolve=True),
        )

    # ── Dataset ─────────────────────────────────────────────────────────
    aug = MAEAugmentation(cfg.augmentation)
    train_dataset = build_dataset(cfg, split="train", transform=aug)
    train_loader = DataLoader(
        train_dataset,
        batch_size=cfg.training.batch_size,
        shuffle=True,
        num_workers=cfg.data.num_workers,
        pin_memory=cfg.data.pin_memory,
        drop_last=True,
    )

    # Fixed sample batch for reconstruction grid
    sample_iter = iter(DataLoader(
        train_dataset,
        batch_size=cfg.logging.num_reconstruction_samples,
        shuffle=True,
        num_workers=0,
        drop_last=False,
    ))
    sample_batch = next(sample_iter)
    sample_imgs = sample_batch["image"].to(device)
    sample_paths = sample_batch["img_path"]

    print(f"Training set size : {len(train_dataset)}")
    print(f"Steps per epoch   : {len(train_loader)}")
    print(f"Mask strategy     : {cfg.model.mask_strategy}")

    # ── Model ────────────────────────────────────────────────────────────
    model = build_mae(cfg).to(device)
    if cfg.training.multi_gpu and torch.cuda.device_count() > 1:
        model = nn.DataParallel(model)
        print(f"Using {torch.cuda.device_count()} GPUs via DataParallel")

    loss_fn = MAELoss(normalize_targets=cfg.loss.normalize_targets)

    # ── Optimizer ────────────────────────────────────────────────────────
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=cfg.training.lr,
        weight_decay=cfg.training.weight_decay,
    )
    mixed_precision = cfg.training.mixed_precision and device.type == "cuda"
    scaler = GradScaler(enabled=mixed_precision)

    # ── Resume ───────────────────────────────────────────────────────────
    start_epoch = 0
    latest_ckpt = find_latest_checkpoint(cfg.project.checkpoint_dir)
    if latest_ckpt:
        start_epoch = load_checkpoint(latest_ckpt, model, optimizer, scaler)

    best_loss = float("inf")
    use_bbox = cfg.model.mask_strategy == "bbox_guided"
    accum_steps = cfg.training.get("grad_accumulation_steps", 1)

    for epoch in range(start_epoch, cfg.training.epochs):
        t0 = time.time()
        model.train()

        lr = get_lr(epoch, cfg.training.lr, cfg.training.warmup_epochs, cfg.training.epochs)
        for pg in optimizer.param_groups:
            pg["lr"] = lr

        epoch_loss = 0.0
        epoch_mask_frac = 0.0

        pbar = tqdm(train_loader, desc=f"Epoch {epoch+1}/{cfg.training.epochs}", leave=False)
        for step, batch in enumerate(pbar):
            imgs = batch["image"].to(device, non_blocking=True)
            img_paths = batch["img_path"]

            yolo_boxes = None
            if use_bbox:
                yolo_boxes = load_yolo_boxes_for_batch(img_paths, cfg.data.img_size)

            with autocast(enabled=mixed_precision):
                pred, targets, keep_mask = model(imgs, yolo_boxes)
                loss = loss_fn(pred, targets, keep_mask) / accum_steps

            scaler.scale(loss).backward()

            if (step + 1) % accum_steps == 0:
                scaler.unscale_(optimizer)
                nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
                scaler.step(optimizer)
                scaler.update()
                optimizer.zero_grad()

            epoch_loss += loss.item() * accum_steps
            epoch_mask_frac += masked_fraction(keep_mask)
            pbar.set_postfix({"loss": f"{loss.item() * accum_steps:.4f}", "lr": f"{lr:.2e}"})

        # Flush any leftover gradients at epoch end
        if len(train_loader) % accum_steps != 0:
            scaler.unscale_(optimizer)
            nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            scaler.step(optimizer)
            scaler.update()
            optimizer.zero_grad()

        epoch_loss /= len(train_loader)
        epoch_mask_frac /= len(train_loader)
        epoch_time = time.time() - t0

        print(
            f"Epoch {epoch+1:4d}/{cfg.training.epochs} | "
            f"loss={epoch_loss:.4f} | mask_frac={epoch_mask_frac:.2f} | "
            f"lr={lr:.2e} | time={epoch_time:.1f}s"
        )

        # ── Reconstruction grid ──────────────────────────────────────────
        recon_img = None
        if (epoch + 1) % cfg.logging.log_every == 0 and cfg.logging.log_reconstruction_grid:
            m = model.module if isinstance(model, nn.DataParallel) else model
            sample_yolo = load_yolo_boxes_for_batch(sample_paths) if use_bbox else None
            masked_in, recon_out, orig = m.get_reconstruction_grid(sample_imgs, sample_yolo)
            recon_img = make_reconstruction_grid(
                masked_in, recon_out, orig,
                n_samples=cfg.logging.num_reconstruction_samples,
            )

        # ── W&B logging ──────────────────────────────────────────────────
        gpu_mem = torch.cuda.max_memory_allocated(device) / 1e9 if device.type == "cuda" else 0.0
        if cfg.logging.wandb and WANDB_AVAILABLE:
            log_dict = {
                "train/loss": epoch_loss,
                "train/mask_fraction": epoch_mask_frac,
                "train/lr": lr,
                "train/gpu_memory_gb": gpu_mem,
                "epoch": epoch + 1,
            }
            if recon_img is not None:
                log_dict["reconstruction"] = recon_img
            wandb.log(log_dict)

        # ── Checkpoint ───────────────────────────────────────────────────
        is_best = epoch_loss < best_loss
        best_loss = min(best_loss, epoch_loss)
        if (epoch + 1) % cfg.training.save_every == 0 or is_best:
            m = model.module if isinstance(model, nn.DataParallel) else model
            save_checkpoint(
                {
                    "epoch": epoch,
                    "model": m.state_dict(),
                    "optimizer": optimizer.state_dict(),
                    "scaler": scaler.state_dict(),
                    "loss": epoch_loss,
                    "cfg": OmegaConf.to_container(cfg, resolve=True),
                },
                cfg.project.checkpoint_dir,
                epoch=epoch + 1,
                is_best=is_best,
            )

    if cfg.logging.wandb and WANDB_AVAILABLE:
        wandb.finish()
    print("Training complete.")


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

def parse_args():
    parser = argparse.ArgumentParser(description="MAE pre-training on ROD dataset")
    parser.add_argument("--config", type=str, default="configs/mae.yaml")
    parser.add_argument("overrides", nargs="*")
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    cfg = OmegaConf.load(args.config)
    if args.overrides:
        cfg = OmegaConf.merge(cfg, OmegaConf.from_dotlist(args.overrides))
    train(cfg)
