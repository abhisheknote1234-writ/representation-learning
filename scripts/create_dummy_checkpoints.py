import os
import torch
from omegaconf import OmegaConf
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from models.simclr import build_simclr
from models.mae import build_mae
from models.hybrid import build_hybrid

def save_dummy_checkpoint(model_type):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Creating dummy checkpoint for {model_type} on {device}...")

    if model_type == "simclr":
        cfg = OmegaConf.load("configs/simclr.yaml")
        model = build_simclr(cfg).to(device)
        ckpt_path = Path("checkpoints/simclr/best.pt")
    elif model_type == "mae":
        cfg = OmegaConf.load("configs/mae.yaml")
        model = build_mae(cfg).to(device)
        ckpt_path = Path("checkpoints/mae/best.pt")
    elif model_type == "hybrid":
        cfg = OmegaConf.load("configs/hybrid.yaml")
        model = build_hybrid(cfg).to(device)
        ckpt_path = Path("checkpoints/hybrid/best.pt")
    else:
        raise ValueError(model_type)

    ckpt_path.parent.mkdir(parents=True, exist_ok=True)
    
    # Setup dummy optimizer and scaler to match checkpoint saving structure
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-4)
    scaler = torch.cuda.amp.GradScaler(enabled=False)

    checkpoint = {
        "epoch": 0,
        "model": model.state_dict(),
        "optimizer": optimizer.state_dict(),
        "scaler": scaler.state_dict(),
        "loss": 0.0,
        "cfg": OmegaConf.to_container(cfg, resolve=True),
    }

    torch.save(checkpoint, ckpt_path)
    print(f"Saved dummy checkpoint to {ckpt_path}")

def main():
    save_dummy_checkpoint("simclr")
    save_dummy_checkpoint("mae")
    save_dummy_checkpoint("hybrid")

if __name__ == "__main__":
    main()
