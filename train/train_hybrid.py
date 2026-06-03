"""
train/train_hybrid.py
---------------------
HybridSSL pre-training script.

Combines SimCLR (contrastive) and MAE (reconstruction) objectives:
  L = (1 - λ) × L_contrastive + λ × L_reconstruction

Also supports sweeping λ ∈ [0, 1] (runs multiple sequential training runs).

Usage
-----
  python train/train_hybrid.py --config configs/hybrid.yaml
  python train/train_hybrid.py --config configs/hybrid.yaml --sweep_lambda
"""

import os
import sys
import time
import argparse
import math
from pathlib import Path
from typing import List, Optional

import torch
import torch.nn as nn
from torch.cuda.amp import GradScaler, autocast
from torch.utils.data import DataLoader
from omegaconf import OmegaConf, DictConfig
from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from data.utils import seed_everything, parse_yolo_annotation, img_path_to_label_path
from data.rod_dataset import build_dataset
from data.augmentations import HybridAugmentation
from models.hybrid import build_hybrid
from losses.nt_xent import NTXentLoss
from losses.mae_loss import MAELoss

try:
    import wandb
    WANDB_AVAILABLE = True
except ImportError:
    WANDB_AVAILABLE = False


# ---------------------------------------------------------------------------
# Helpers (shared with other training scripts)
# ---------------------------------------------------------------------------

def get_lr(epoch, base_lr, warmup_epochs, total_epochs):
    if epoch < warmup_epochs:
        return base_lr * (epoch + 1) / warmup_epochs
    progress = (epoch - warmup_epochs) / max(1, total_epochs - warmup_epochs)
    return base_lr * 0.5 * (1 + math.cos(math.pi * progress))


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
    p = Path(ckpt_dir)
    if not p.exists():
        return None
    files = sorted(p.glob("epoch_*.pt"))
    return str(files[-1]) if files else None


def load_yolo_boxes_for_batch(img_paths: List[str], img_size: int = 224):
    boxes = []
    for path in img_paths:
        label_path = img_path_to_label_path(path)
        if not os.path.exists(label_path):
            boxes.append(None)
            continue
        annots = parse_yolo_annotation(label_path, img_size, img_size)
        if not annots:
            boxes.append(None)
            continue
        cls_id, x1, y1, x2, y2 = annots[0]
        cx = ((x1 + x2) / 2) / img_size
        cy = ((y1 + y2) / 2) / img_size
        bw = (x2 - x1) / img_size
        bh = (y2 - y1) / img_size
        boxes.append((cx, cy, bw, bh))
    return boxes


# ---------------------------------------------------------------------------
# Single training run with a fixed λ value
# ---------------------------------------------------------------------------

def train_one_lambda(cfg: DictConfig, lambda_val: float) -> dict:
    """
    Train HybridSSL for a fixed λ.

    Returns a dict with training metrics for downstream analysis.
    """
    seed_everything(cfg.project.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    run_name = f"{cfg.project.run_name}-lambda{lambda_val:.2f}"
    ckpt_dir = os.path.join(cfg.project.checkpoint_dir, f"lambda_{lambda_val:.2f}")
    os.makedirs(ckpt_dir, exist_ok=True)

    if cfg.logging.wandb and WANDB_AVAILABLE:
        wandb.init(
            project=cfg.project.name,
            name=run_name,
            config={**OmegaConf.to_container(cfg, resolve=True), "lambda": lambda_val},
            reinit=True,
        )

    # ── Dataset ─────────────────────────────────────────────────────────
    aug = HybridAugmentation(cfg.augmentation)
    dataset = build_dataset(cfg, split="train", transform=aug)
    loader = DataLoader(
        dataset,
        batch_size=cfg.training.batch_size,
        shuffle=True,
        num_workers=cfg.data.num_workers,
        pin_memory=cfg.data.pin_memory,
        drop_last=True,
    )

    # ── Model ────────────────────────────────────────────────────────────
    # Override λ in the config
    cfg_copy = OmegaConf.to_container(cfg, resolve=True)
    cfg_copy["model"]["lambda_reconstruction"] = lambda_val
    cfg_copy = OmegaConf.create(cfg_copy)

    model = build_hybrid(cfg_copy).to(device)
    if cfg.training.multi_gpu and torch.cuda.device_count() > 1:
        model = nn.DataParallel(model)

    contrastive_loss_fn = NTXentLoss(temperature=cfg.loss.temperature)
    recon_loss_fn = MAELoss(normalize_targets=cfg.loss.normalize_targets)

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=cfg.training.lr,
        weight_decay=cfg.training.weight_decay,
    )
    mixed_precision = cfg.training.mixed_precision and device.type == "cuda"
    scaler = GradScaler(enabled=mixed_precision)

    start_epoch = 0
    latest_ckpt = find_latest_checkpoint(ckpt_dir)
    if latest_ckpt:
        start_epoch = load_checkpoint(latest_ckpt, model, optimizer, scaler)

    best_loss = float("inf")
    use_bbox = cfg.model.mask_strategy == "bbox_guided"
    epoch_losses = []
    accum_steps = cfg.training.get("grad_accumulation_steps", 1)

    for epoch in range(start_epoch, cfg.training.epochs):
        t0 = time.time()
        model.train()

        lr = get_lr(epoch, cfg.training.lr, cfg.training.warmup_epochs, cfg.training.epochs)
        for pg in optimizer.param_groups:
            pg["lr"] = lr

        epoch_loss = 0.0
        epoch_l_con = 0.0
        epoch_l_rec = 0.0

        pbar = tqdm(loader, desc=f"[λ={lambda_val:.2f}] Epoch {epoch+1}/{cfg.training.epochs}", leave=False)
        for step, batch in enumerate(pbar):
            # HybridAugmentation returns (view1, view2, view3)
            views = batch["image"]
            v1 = views[0].to(device, non_blocking=True)
            v2 = views[1].to(device, non_blocking=True)
            v3 = views[2].to(device, non_blocking=True)
            img_paths = batch["img_path"]

            yolo_boxes = load_yolo_boxes_for_batch(img_paths) if use_bbox else None

            with autocast(enabled=mixed_precision):
                z1, z2, pred, mae_targets, keep_mask, cls1 = model(v1, v2, v3, yolo_boxes)
                l_con = contrastive_loss_fn(z1, z2)
                l_rec = recon_loss_fn(pred, mae_targets, keep_mask)
                loss = ((1 - lambda_val) * l_con + lambda_val * l_rec) / accum_steps

            scaler.scale(loss).backward()

            if (step + 1) % accum_steps == 0:
                scaler.unscale_(optimizer)
                nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
                scaler.step(optimizer)
                scaler.update()
                optimizer.zero_grad()

            epoch_loss += loss.item() * accum_steps
            epoch_l_con += l_con.item()
            epoch_l_rec += l_rec.item()
            pbar.set_postfix({"loss": f"{loss.item() * accum_steps:.4f}"})

        # Flush any leftover gradients at epoch end
        if len(loader) % accum_steps != 0:
            scaler.unscale_(optimizer)
            nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            scaler.step(optimizer)
            scaler.update()
            optimizer.zero_grad()

        n_steps = len(loader)
        epoch_loss /= n_steps
        epoch_l_con /= n_steps
        epoch_l_rec /= n_steps
        epoch_losses.append(epoch_loss)
        epoch_time = time.time() - t0

        print(
            f"  [λ={lambda_val:.2f}] Epoch {epoch+1:3d} | "
            f"loss={epoch_loss:.4f} (con={epoch_l_con:.4f}, rec={epoch_l_rec:.4f}) | "
            f"lr={lr:.2e} | {epoch_time:.1f}s"
        )

        gpu_mem = torch.cuda.max_memory_allocated(device) / 1e9 if device.type == "cuda" else 0.0
        if cfg.logging.wandb and WANDB_AVAILABLE:
            wandb.log({
                "train/total_loss": epoch_loss,
                "train/contrastive_loss": epoch_l_con,
                "train/reconstruction_loss": epoch_l_rec,
                "train/lr": lr,
                "train/gpu_memory_gb": gpu_mem,
                "epoch": epoch + 1,
                "lambda": lambda_val,
            })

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
                    "lambda": lambda_val,
                    "cfg": OmegaConf.to_container(cfg, resolve=True),
                },
                ckpt_dir,
                epoch=epoch + 1,
                is_best=is_best,
            )

    if cfg.logging.wandb and WANDB_AVAILABLE:
        wandb.finish()

    return {"lambda": lambda_val, "final_loss": epoch_loss, "best_loss": best_loss}


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

def parse_args():
    parser = argparse.ArgumentParser(description="HybridSSL pre-training on ROD dataset")
    parser.add_argument("--config", type=str, default="configs/hybrid.yaml")
    parser.add_argument("--sweep_lambda", action="store_true",
                        help="Run a sweep over all lambda values in config.lambda_sweep")
    parser.add_argument("overrides", nargs="*")
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    cfg = OmegaConf.load(args.config)
    if args.overrides:
        cfg = OmegaConf.merge(cfg, OmegaConf.from_dotlist(args.overrides))

    if args.sweep_lambda:
        lambda_values = list(cfg.lambda_sweep)
        print(f"Running lambda sweep: {lambda_values}")
        results = []
        for lam in lambda_values:
            print(f"\n{'='*60}")
            print(f"Training with λ = {lam}")
            print('='*60)
            result = train_one_lambda(cfg, lam)
            results.append(result)
        print("\nSweep results:")
        for r in results:
            print(f"  λ={r['lambda']:.2f} → best_loss={r['best_loss']:.4f}")
    else:
        lambda_val = cfg.model.lambda_reconstruction
        train_one_lambda(cfg, lambda_val)
