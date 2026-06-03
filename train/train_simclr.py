"""
train/train_simclr.py
---------------------
SimCLR pre-training script.

Features
--------
- OmegaConf config loading (all hparams in configs/simclr.yaml)
- Mixed precision training (torch.cuda.amp)
- CosineAnnealingLR with linear warm-up
- Gradient accumulation for large effective batch sizes
- DataParallel multi-GPU support
- Graceful checkpoint resume
- W&B logging: loss, LR, alignment, uniformity, GPU memory
- tqdm progress bars
- Reproducible seeding

Usage
-----
  python train/train_simclr.py --config configs/simclr.yaml
  python train/train_simclr.py --config configs/simclr.yaml --resume  # auto-resume
"""

import os
import sys
import time
import argparse
import math
from pathlib import Path

import torch
import torch.nn as nn
from torch.cuda.amp import GradScaler, autocast
from torch.utils.data import DataLoader
from omegaconf import OmegaConf
from tqdm import tqdm

# ── Local imports ──────────────────────────────────────────────────────────
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from data.utils import seed_everything
from data.rod_dataset import build_dataset
from data.augmentations import SimCLRAugmentation
from models.simclr import build_simclr
from losses.nt_xent import NTXentLoss, alignment_loss, uniformity_loss

try:
    import wandb
    WANDB_AVAILABLE = True
except ImportError:
    WANDB_AVAILABLE = False


# ---------------------------------------------------------------------------
# Learning rate schedule helpers
# ---------------------------------------------------------------------------

def get_lr(
    epoch: int,
    base_lr: float,
    warmup_epochs: int,
    total_epochs: int,
) -> float:
    """Linear warm-up followed by cosine annealing."""
    if epoch < warmup_epochs:
        return base_lr * (epoch + 1) / warmup_epochs
    progress = (epoch - warmup_epochs) / max(1, total_epochs - warmup_epochs)
    return base_lr * 0.5 * (1 + math.cos(math.pi * progress))


# ---------------------------------------------------------------------------
# Checkpoint helpers
# ---------------------------------------------------------------------------

def save_checkpoint(
    state: dict,
    ckpt_dir: str,
    epoch: int,
    is_best: bool = False,
) -> None:
    os.makedirs(ckpt_dir, exist_ok=True)
    path = os.path.join(ckpt_dir, f"epoch_{epoch:04d}.pt")
    torch.save(state, path)
    if is_best:
        best_path = os.path.join(ckpt_dir, "best.pt")
        torch.save(state, best_path)
    print(f"  [ckpt] saved → {path}")


def load_checkpoint(
    ckpt_path: str,
    model: nn.Module,
    optimizer: torch.optim.Optimizer,
    scaler: GradScaler,
) -> int:
    """Load checkpoint; return next epoch to run."""
    ckpt = torch.load(ckpt_path, map_location="cpu")
    model.load_state_dict(ckpt["model"])
    optimizer.load_state_dict(ckpt["optimizer"])
    scaler.load_state_dict(ckpt["scaler"])
    epoch = ckpt["epoch"] + 1
    print(f"  [ckpt] resumed from epoch {ckpt['epoch']} ({ckpt_path})")
    return epoch


def find_latest_checkpoint(ckpt_dir: str) -> str | None:
    """Return the latest epoch checkpoint path, or None if no checkpoint exists."""
    ckpt_dir = Path(ckpt_dir)
    if not ckpt_dir.exists():
        return None
    files = sorted(ckpt_dir.glob("epoch_*.pt"))
    return str(files[-1]) if files else None


# ---------------------------------------------------------------------------
# Main training function
# ---------------------------------------------------------------------------

def train(cfg) -> None:
    # ── Setup ──────────────────────────────────────────────────────────
    seed_everything(cfg.project.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    os.makedirs(cfg.project.checkpoint_dir, exist_ok=True)
    os.makedirs(cfg.project.output_dir, exist_ok=True)

    # ── W&B ────────────────────────────────────────────────────────────
    if cfg.logging.wandb and WANDB_AVAILABLE:
        wandb.init(
            project=cfg.project.name,
            name=cfg.project.run_name,
            config=OmegaConf.to_container(cfg, resolve=True),
        )

    # ── Dataset / DataLoader ────────────────────────────────────────────
    aug = SimCLRAugmentation(cfg.augmentation)
    train_dataset = build_dataset(cfg, split="train", transform=aug)
    train_loader = DataLoader(
        train_dataset,
        batch_size=cfg.training.batch_size,
        shuffle=True,
        num_workers=cfg.data.num_workers,
        pin_memory=cfg.data.pin_memory,
        drop_last=True,
    )

    print(f"Training set size: {len(train_dataset)} images")
    print(f"Steps per epoch: {len(train_loader)}")

    # ── Model ───────────────────────────────────────────────────────────
    model = build_simclr(cfg).to(device)
    if cfg.training.multi_gpu and torch.cuda.device_count() > 1:
        model = nn.DataParallel(model)
        print(f"Using {torch.cuda.device_count()} GPUs via DataParallel")

    # ── Loss ────────────────────────────────────────────────────────────
    loss_fn = NTXentLoss(temperature=cfg.loss.temperature)

    # ── Optimizer ───────────────────────────────────────────────────────
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=cfg.training.lr,
        weight_decay=cfg.training.weight_decay,
    )

    # ── Mixed precision scaler ──────────────────────────────────────────
    mixed_precision = cfg.training.mixed_precision and device.type == "cuda"
    scaler = GradScaler(enabled=mixed_precision)

    # ── Checkpoint resume ───────────────────────────────────────────────
    start_epoch = 0
    latest_ckpt = find_latest_checkpoint(cfg.project.checkpoint_dir)
    if latest_ckpt:
        start_epoch = load_checkpoint(latest_ckpt, model, optimizer, scaler)

    # ── Training loop ───────────────────────────────────────────────────
    accum_steps = cfg.training.grad_accumulation_steps
    best_loss = float("inf")

    for epoch in range(start_epoch, cfg.training.epochs):
        t0 = time.time()
        model.train()

        # Update learning rate manually (warm-up + cosine)
        lr = get_lr(epoch, cfg.training.lr, cfg.training.warmup_epochs, cfg.training.epochs)
        for pg in optimizer.param_groups:
            pg["lr"] = lr

        epoch_loss = 0.0
        optimizer.zero_grad()

        pbar = tqdm(
            enumerate(train_loader),
            total=len(train_loader),
            desc=f"Epoch {epoch+1}/{cfg.training.epochs}",
            leave=False,
        )

        for step, batch in pbar:
            # batch["image"] is a tuple (view1, view2) from SimCLRAugmentation
            views = batch["image"]
            x1, x2 = views[0].to(device, non_blocking=True), views[1].to(device, non_blocking=True)

            with autocast(enabled=mixed_precision):
                z1, z2, h1, h2 = model(x1, x2)
                loss = loss_fn(z1, z2) / accum_steps

            scaler.scale(loss).backward()

            if (step + 1) % accum_steps == 0:
                scaler.unscale_(optimizer)
                nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
                scaler.step(optimizer)
                scaler.update()
                optimizer.zero_grad()

            epoch_loss += loss.item() * accum_steps
            pbar.set_postfix({"loss": f"{loss.item() * accum_steps:.4f}", "lr": f"{lr:.2e}"})

        # Flush any leftover gradients at epoch end if train_loader is not divisible by accum_steps
        if len(train_loader) % accum_steps != 0:
            scaler.unscale_(optimizer)
            nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            scaler.step(optimizer)
            scaler.update()
            optimizer.zero_grad()

        epoch_loss /= len(train_loader)
        epoch_time = time.time() - t0

        # ── Alignment + uniformity (every log_every epochs) ────────────
        align_val, uniform_val = None, None
        if (epoch + 1) % cfg.logging.log_every == 0 and cfg.logging.log_alignment_uniformity:
            model.eval()
            with torch.no_grad():
                sample_batch = next(iter(train_loader))
                sv = sample_batch["image"]
                sv1, sv2 = sv[0][:256].to(device), sv[1][:256].to(device)
                with autocast(enabled=mixed_precision):
                    sz1, sz2, sh1, sh2 = model(sv1, sv2)
                align_val = alignment_loss(sz1, sz2).item()
                uniform_val = uniformity_loss(sz1).item()

        # ── Logging ─────────────────────────────────────────────────────
        gpu_mem = torch.cuda.max_memory_allocated(device) / 1e9 if device.type == "cuda" else 0.0
        print(
            f"Epoch {epoch+1:4d}/{cfg.training.epochs} | "
            f"loss={epoch_loss:.4f} | lr={lr:.2e} | "
            f"time={epoch_time:.1f}s | GPU={gpu_mem:.1f}GB"
            + (f" | align={align_val:.4f}" if align_val is not None else "")
            + (f" | uniform={uniform_val:.4f}" if uniform_val is not None else "")
        )

        if cfg.logging.wandb and WANDB_AVAILABLE:
            log_dict = {
                "train/loss": epoch_loss,
                "train/lr": lr,
                "train/gpu_memory_gb": gpu_mem,
                "epoch": epoch + 1,
            }
            if align_val is not None:
                log_dict["train/alignment"] = align_val
                log_dict["train/uniformity"] = uniform_val
            wandb.log(log_dict)

        # ── Checkpointing ────────────────────────────────────────────────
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
    parser = argparse.ArgumentParser(description="SimCLR pre-training on ROD dataset")
    parser.add_argument("--config", type=str, default="configs/simclr.yaml",
                        help="Path to YAML config file")
    parser.add_argument("--resume", action="store_true",
                        help="Auto-resume from latest checkpoint if available")
    parser.add_argument(
        "overrides", nargs="*",
        help="OmegaConf overrides, e.g. training.batch_size=128"
    )
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    cfg = OmegaConf.load(args.config)
    if args.overrides:
        cfg = OmegaConf.merge(cfg, OmegaConf.from_dotlist(args.overrides))
    train(cfg)
